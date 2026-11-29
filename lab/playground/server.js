/*
 * server.js - ort-playground: the lab's tasks for a web page, over a WebSocket.
 *
 *   qjsm lab/playground/server.js [--port N] [--host ADDR] [--models DIR]
 *                                 [--tmp DIR] [--config FILE] [--local] [--music] [--help]
 *
 * One WebSocket carries everything: text frames are JSON control, binary
 * frames are files and pictures. The server also answers GET / with play.html
 * (so `qjsm lab/playground/server.js` is a complete local playground) and
 * GET /health with a JSON summary. TLS is not done here: the public instance
 * listens on loopback behind nginx (deploy/).
 *
 * The page asks, the server answers, every request has a number id:
 *   { id, op: 'tasks' }                      the tasks, limits, ORT version
 *   { id, op: 'models' }                     the models that can run now
 *   { id, op: 'search', q, task }            Hugging Face models to add
 *   { id, op: 'get', repo, file }            download one, check it, add it
 *   binary: uint32le n, n bytes of JSON { id, task, models: [key], options },
 *           then the file                    run the models on the file
 * and a job answers per model, in order:
 *   { id, status } ... { id, model, result, ms } or { id, model, error }
 *   binary: uint32le n, JSON { id, model, kind: 'png' }, then the PNG
 *   { id, done: true, ms }                   after the last model
 *
 * Models are the curated ones of playground.json plus the ones visitors
 * add from the Hub (search, get). Added models are limited in size, kept
 * within a disk quota (the least recently used go first), must look like a
 * picture classifier, a cut-out or a sound tagger, and at most limits.loadedAdded
 * of them stay in memory. Only huggingface.co repositories can be named.
 * Uploads and models are decoded and run by OpenCV, libsndfile and ONNX
 * Runtime: run this as an unprivileged user with a memory limit.
 */
import * as fsx from 'fs';
import fs from 'fs';
import path from 'path';
import process from 'process';
import { execSync } from 'child_process';
import * as std from 'std';
import * as cv from 'opencv';
import * as ort from 'ort';
import { performance } from 'perf_hooks';
import { download, files as hubFiles, search as hubSearch } from '../ort-shell.js';
import { open } from '../model.js';
import * as tasks from '../tasks.js';
import { loadMono, saveWav } from '../audio.js';

/* the music tasks need fluidsynth, stk, aubio and the nn/ code: a server without them offers the other tasks */
let music = null;

try {
  const midi = await import('../midi-model.js');
  const synth = await import('../../nn/models/synth-params.js');
  const match = await import('../../nn/synths/match.js');

  music = { ...midi, SynthParams: synth.SynthParams, ...match };
} catch(e) {
  console.log('music tasks off:', e.message.split('\n')[0]);
}

const here = import.meta.url.replace(/^file:\/\//, '').replace(/[^/]*$/, '');

const opt = { music: false, port: 8780, host: '127.0.0.1', models: 'models', tmp: 'out/playground/tmp', config: here + 'playground.json' };
const args = process.argv.slice(2);

const usage = `usage: ort-playground [options]      (or: qjsm lab/playground/server.js [options])

The lab's tasks for a web page: serves play.html and a WebSocket on one port. Open http://localhost:${opt.port}
after the start. The first start downloads the curated models (about 25 MB).

  --port N       port to listen on, default ${opt.port}
  --host ADDR    address to listen on, default ${opt.host} (loopback; put nginx in front for the public)
  --models DIR   where models are kept, default ${opt.models}
  --tmp DIR      scratch space for uploads and results, default ${opt.tmp}
  --config FILE  models, tasks, limits and allowed origins, default ${path.relative('.', opt.config) || opt.config}
  --music        download the music models that are big (the 940 MB MIDI composer) at start; without it they are
                 offered only when their files are already in the models directory
  --local        skip the Origin check (for a page that is not served by this server)
  -h, --help     this text

Run it as an unprivileged user with a memory limit: uploads and models are decoded by OpenCV, libsndfile and
ONNX Runtime. GET /health gives a JSON summary. More in doc/playground.md.
`;

for(let i = 0; i < args.length; i++) {
  const a = args[i];

  if(a == '-h' || a == '--help') {
    process.stdout.write(usage);
    process.exit(0);
  } else if(a == '--local') opt.local = true;
  else if(a == '--music') opt.music = true;
  else if(a.startsWith('--') && a.slice(2) in opt && i + 1 < args.length) opt[a.slice(2)] = args[++i];
  else {
    process.stderr.write(`ort-playground: unknown option ${a}\n`);
    process.exit(1);
  }
}

const config = JSON.parse(fs.readFileSync(opt.config, 'utf8'));
const limits = config.limits;
const origins = new Set(config.origins);
const taskByKey = new Map(config.tasks.map(t => [t.key, t]));
const registry = new Map();
const loaded = new Map();
const hits = new Map();
const windows = new Map();
const decoder = new TextDecoder();
const encoder = new TextEncoder();
const indexFile = path.join(opt.models, 'playground-index.json');
let queued = 0;
let chain = Promise.resolve();

fs.mkdirSync(opt.tmp, { recursive: true });
fs.mkdirSync(opt.models, { recursive: true });

/* one line to the log with the time in front */
function log(...a) {
  console.log(new Date().toISOString().slice(11, 19), ...a);
}

const clamp = (v, lo, hi, d) => (Number.isFinite(+v) ? Math.min(hi, Math.max(lo, +v)) : d);
const keyOf = (repo, file) => `${repo}:${file}`;

/* at most `max` events of one kind per address within `ms` */
function allow(kind, ip, max, ms) {
  const k = `${kind} ${ip}`;
  const now = Date.now();
  const w = (windows.get(k) || []).filter(x => now - x < ms);

  if(w.length >= max) return false;

  w.push(now);
  windows.set(k, w);

  return true;
}

/* ------------------------------------------------------------ the models */

function saveIndex() {
  const out = {};

  for(const m of registry.values()) if(!m.curated) out[m.key] = { repo: m.repo, file: m.file, size: m.size, used: m.used };

  fs.writeFileSync(indexFile, JSON.stringify(out, null, 1));
}

/* what a model can do, from its inputs and outputs: ['classify', 'segment', 'tag'] */
function kindsOf(model) {
  const [i] = model.inputs;
  const [o] = model.outputs;
  const kinds = [];

  if(!i || !o || i.type != 'float32' || !i.dims || !o.dims) return kinds;

  const d = i.dims;
  const picture = d.length == 4 && (d[1] == 3 || d[3] == 3 || (d[1] < 0 && d[2] < 0 && d[3] < 0));

  if(picture && o.dims.length == 2 && model.labels) kinds.push('classify');
  if(picture && o.dims.length == 4 && o.dims[2] != 3 && (o.dims[2] < 0 || o.dims[2] >= 8)) kinds.push('segment');
  if(!picture && i.dims.length <= 2 && o.dims.length == 2) kinds.push('tag');

  return kinds;
}

/* the model of a registry entry, opened on first use; added models are released least recently used first */
function modelOf(m) {
  if(!loaded.has(m.key)) {
    /* two intra-op threads per model: one visitor's job leaves cores for the others */
    loaded.set(m.key, open(m.path, { intraOpThreads: 2 }));

    const added = [...loaded.keys()].filter(k => !registry.get(k).curated);

    while(added.length > limits.loadedAdded) {
      const old = added.shift();

      loaded.get(old).session.release();
      loaded.delete(old);
    }
  }

  m.used = Date.now();

  return loaded.get(m.key);
}

/* the code a visitor can run on their machine, per task */
function codeFor(kind, m) {
  if(kind == 'compose') return `// ort-shell:  .compose --fetch --patch 0,33,48 --drums --events 200 --seed 3 --play\n// or:        qjsm examples/midi-model.js --patch 0,33,48 --drums --events 200`;
  if(kind == 'match') return `// find the synth parameters of a note (own model ${m.key}):\n//   qjsm tools/match-synth.js note.wav --refine 100\n// or in the shell:  .use synth-params note.wav --refine 100`;

  const ext = kind == 'tag' ? 'clip.wav' : 'photo.jpg';
  const call = { classify: `tasks.classify(m, '${ext}')`, segment: `tasks.vectorize(m, '${ext}').svg`, tag: `tasks.classifyAudio(m, '${ext}')` }[kind];

  return `// ort-shell:  .download ${m.repo} --file ${m.file}\n// then in the lab REPL (qjsm -i lab/lab.js):\nm = openModel('models/${m.repo.replace('/', '--')}/${m.file}')\n${call}`;
}

function describeModel(m) {
  return { key: m.key, repo: m.repo, file: m.file, about: m.about || '', size: m.size, curated: !!m.curated, own: !!m.own, kinds: m.kinds, code: Object.fromEntries(m.kinds.map(k => [k, codeFor(k, m)])) };
}

/* register a downloaded model file: open it, see what it can do */
function register(repo, file, extra) {
  const p = path.join(opt.models, repo.replace('/', '--'), file);
  const m = { key: keyOf(repo, file), repo, file, path: p, size: fs.statSync(p).size, used: Date.now(), ...extra };

  registry.set(m.key, m);
  m.kinds = kindsOf(modelOf(m));

  return m;
}

function remove(m) {
  loaded.delete(m.key);
  registry.delete(m.key);
  fsx.rmSync(path.join(opt.models, m.repo.replace('/', '--')), { recursive: true, force: true });
}

/* make room for `need` bytes of added models: least recently used first */
function makeRoom(need) {
  const added = () => [...registry.values()].filter(m => !m.curated);
  let total = added().reduce((a, m) => a + m.size, 0);

  for(const m of added().sort((a, b) => a.used - b.used)) {
    if(total + need <= limits.cacheMB * 1048576) break;

    log('evicting', m.key);
    total -= m.size;
    loaded.get(m.key)?.session.release();
    remove(m);
  }

  saveIndex();
}

/* an optional task (music) is offered only while a model can do it */
function offered() {
  return config.tasks.filter(t => !t.optional || [...registry.values()].some(m => m.kinds.includes(t.key)));
}

const hubName = /^[A-Za-z0-9][\w.-]{0,95}\/[A-Za-z0-9][\w.-]{0,95}$/;
const hubFile = /^[\w.\/-]{1,200}\.onnx$/;

/* @returns {Promise<object>} the described model; downloads, checks and registers it */
async function addModel(ws, id, repo, file) {
  if(!config.downloads) throw new Error('adding models is switched off on this server');
  if(typeof repo != 'string' || typeof file != 'string' || !hubName.test(repo) || !hubFile.test(file) || file.includes('..')) throw new Error('that is not a model on the Hub');

  const have = registry.get(keyOf(repo, file));

  if(have) return describeModel(have);

  if(!allow('get', ws.data.ip, limits.downloadsPerHour, 3600000)) throw new Error('too many downloads from your address, try again later');

  send(ws, { id, status: 'checking' });

  const list = await hubFiles(repo);
  const f = list.find(x => x.file == file);

  if(!f) throw new Error('that file is not in the repository');
  if(f.data) throw new Error('models with external weight files are not supported here');
  if(f.size > limits.maxModelMB * 1048576) throw new Error(`models up to ${limits.maxModelMB} MB, that one is ${Math.round(f.size / 1048576)} MB`);

  makeRoom(f.size);
  send(ws, { id, status: 'downloading' });

  await download(repo, { file, out: opt.models });

  let m;

  try {
    m = register(repo, file, { about: '' });
  } catch(e) {
    remove({ key: keyOf(repo, file), repo });
    throw new Error('this server cannot run that model: ' + e.message.split('\n')[0].slice(0, 120));
  }

  if(!m.kinds.length) {
    remove(m);
    throw new Error('that model is not a picture classifier, a cut-out model or a sound tagger');
  }

  saveIndex();
  log(ws.data.ip, 'added', m.key, m.kinds.join(','));

  return describeModel(m);
}

/* the Hub models a visitor can add for a task, as cards */
async function searchHub(q, task) {
  const t = taskByKey.get(task);
  const key = `${task} ${q}`;
  const cached = hits.get(key);

  if(cached && Date.now() - cached.at < 600000) return cached.list;

  const found = await hubSearch({ q: q || undefined, task: t.search, fp32: true, maxMb: limits.maxModelMB, limit: 8, desc: true });
  const list = [];

  for(const h of found) {
    const f = h.files.filter(x => !x.data).sort((a, b) => a.size - b.size)[0];

    if(f) list.push({ repo: h.id, url: h.url, downloads: h.downloads, likes: h.likes, about: h.description, file: f.file, size: f.size });
  }

  hits.set(key, { at: Date.now(), list });

  return list;
}

/* ------------------------------------------------------------ the jobs */

/* sniff the container of an audio upload, libsndfile wants a file name */
function audioExt(b) {
  const s = String.fromCharCode(...b.subarray(0, 4));

  return { RIFF: 'wav', fLaC: 'flac', OggS: 'ogg', FORM: 'aiff', caff: 'caf' }[s] || 'bin';
}

function toPicture(bytes) {
  const raw = new cv.Mat(1, bytes.length, cv.CV_8UC1);

  raw.data.set(bytes);

  const img = cv.imdecode(raw, cv.IMREAD_COLOR);

  if(!img || img.empty()) throw new Error('that file is not a picture this server can read');
  if(img.rows * img.cols > limits.maxPixels) throw new Error('that picture is too large');

  const side = Math.max(img.cols, img.rows);

  if(side <= limits.longestSide) return img;

  const k = limits.longestSide / side;
  const small = new cv.Mat();

  cv.resize(img, small, new cv.Size(Math.round(img.cols * k), Math.round(img.rows * k)), 0, 0, cv.INTER_AREA);

  return small;
}

const tick = () => new Promise(r => setTimeout(r, 0));
const engines = new Map();

const readBytes = file => {
  const f = std.open(file, 'rb');

  f.seek(0, std.SEEK_END);

  const n = f.tell();
  const buf = new ArrayBuffer(n);

  f.seek(0, std.SEEK_SET);
  f.read(buf, 0, n);
  f.close();

  return buf;
};

const unlink = file => {
  try {
    fs.unlinkSync(file);
  } catch(e) {}
};

/* the MIDI composer: instruments (or an uploaded .mid to continue) in, a .mid and a rendered .wav out. The model steps
 * one event at a time, so the event loop gets a turn between events and other visitors are not frozen for 10 s. */
async function runCompose(m, input, options, ctx) {
  if(!engines.has(m.key)) engines.set(m.key, music.openMidiModel(m.dir, { threads: 2 }));

  const patches = (Array.isArray(options.patches) ? options.patches : [0]).slice(0, 6).map(p => Math.floor(clamp(p, 0, 127, 0)));
  const base = path.join(opt.tmp, `compose-${Date.now()}-${Math.random().toString(36).slice(2)}`);
  const o = {
    loaded: engines.get(m.key),
    events: Math.floor(clamp(options.events, 8, limits.maxEvents, 64)),
    bpm: Math.floor(clamp(options.bpm, 40, 240, 120)),
    temp: clamp(options.temp, 0.3, 1.6, 1),
    topK: Math.floor(clamp(options.topK, 1, 50, 20)),
    seed: Math.floor(clamp(options.seed, 0, 2147483647, 0)),
    drums: !!options.drums,
    patches,
    out: base,
    rate: 22050
  };

  if(input.mid) {
    if(music.readMidi(input.mid).notes.length > limits.maxMidiNotes) throw new Error(`that MIDI file has more than ${limits.maxMidiNotes} notes, please use a shorter one`);

    o.from = input.mid;
  }

  try {
    const steps = music.composeSteps(o);
    let r;

    for(;;) {
      const s = steps.next();

      if(s.done) {
        r = s.value;
        break;
      }

      ctx.progress(`composing ${s.value.made}/${s.value.total}`);
      await tick();
    }

    return {
      result: { kind: 'music', events: r.made, fromFile: !!o.from, notes: r.notes, beats: Math.round(r.beats), seconds: Math.round(r.seconds * 10) / 10 },
      files: [{ kind: 'audio', mime: 'audio/wav', body: readBytes(r.wav) }, { kind: 'midi', mime: 'audio/midi', body: readBytes(r.mid) }]
    };
  } finally {
    unlink(`${base}.mid`);
    unlink(`${base}.wav`);
  }
}

/* the self-trained synth model: a note in, the parameters of the STK patch that sounds most like it, and that patch rendered */
async function runMatch(m, input, options) {
  if(!engines.has(m.key)) engines.set(m.key, music.SynthParams.load(readBytes(m.weights)));

  const model = engines.get(m.key);
  const { spec } = model;
  const { data } = loadMono(input.file, spec.sampleRate, { offset: clamp(options.offset, 0, 3600, 0), seconds: 3 });
  const note = music.cutNote(data, spec);

  if(!note) throw new Error('that sound is silent');

  let midi = music.detectMidi(note, spec);

  if(midi < 0) throw new Error('that sound has no clear pitch, this model matches single notes');

  const { midiMin, midiMax } = spec.protocol;
  const r = music.matchNote(model, note, Math.min(midiMax, Math.max(midiMin, midi)));
  const wav = path.join(opt.tmp, `match-${Date.now()}-${Math.random().toString(36).slice(2)}.wav`);

  try {
    saveWav(wav, Float32Array.from(r.audio), spec.sampleRate);

    return {
      result: {
        kind: 'synth',
        synth: spec.name,
        midi,
        trained: `${midiMin}..${midiMax}`,
        distance: Math.round(r.distance * 100) / 100,
        params: spec.params.map(p => ({ name: p.name, value: p.type == 'choice' ? p.choices[r.values[p.name]] : +r.values[p.name].toPrecision(3), unit: p.unit || '' }))
      },
      files: [{ kind: 'audio', mime: 'audio/wav', body: readBytes(wav) }]
    };
  } finally {
    unlink(wav);
  }
}

/* run one model on a prepared input; @returns {Promise<{ result: object, png?: ArrayBuffer, files?: {kind, mime, body}[] }>}
 * ctx.progress(text) tells the visitor how far a long job is */
async function runModel(kind, m, input, options, ctx) {
  if(m.runner == 'midi-model') return runCompose(m, input, options, ctx);
  if(m.runner == 'synth-params') return runMatch(m, input, options);

  const model = modelOf(m);

  if(kind == 'classify') {
    const found = tasks.classify(model, input.img, { top: clamp(options.top, 1, 10, 5) });

    return { result: { kind: 'classes', items: found.map(h => ({ label: h.label, p: h.p })) } };
  }

  if(kind == 'segment') {
    const o = { smooth: options.smooth !== false, epsilon: clamp(options.epsilon, 0.5, 6, 2), minArea: clamp(options.minArea, 0, 5000, 100) };
    const { seg, traced } = tasks.vectorize(model, input.img, o);

    return { result: { kind: 'mask', width: input.img.cols, height: input.img.rows, paths: traced.paths.length, svg: traced.svg({ fill: '#e33' }) }, png: cv.imencode('.png', seg.overlay) };
  }

  const found = tasks.classifyAudio(model, input.file, { top: clamp(options.top, 1, 10, 5), offset: clamp(options.offset, 0, 3600, 0), seconds: 10 });

  return { result: { kind: 'classes', items: found.map(h => ({ label: h.label, p: h.p })) } };
}

const send = (ws, o) => ws.send(JSON.stringify(o));

function sendBinary(ws, head, body) {
  const h = encoder.encode(JSON.stringify(head));
  const out = new Uint8Array(4 + h.length + body.byteLength);

  new DataView(out.buffer).setUint32(0, h.length, true);
  out.set(h, 4);
  out.set(new Uint8Array(body), 4 + h.length);
  ws.send(out.buffer);
}

/* the message a visitor sees for a failure; details stay in the log */
function plain(e) {
  if(/^that (MIDI|sound)/.test(e.message)) return e.message;

  return /not a picture|too large|no audio|libsndfile|not a MIDI/.test(e.message) ? 'that file could not be read' : 'the job failed';
}

/* one job from a binary frame: the same file through each chosen model, always ends with `done` or an error */
function job(ws, buf) {
  let head, t, bytes, chosen;

  try {
    const n = buf.byteLength >= 4 ? new DataView(buf).getUint32(0, true) : -1;

    if(n < 2 || n > 4096 || 4 + n > buf.byteLength) throw new Error('bad request');

    head = JSON.parse(decoder.decode(new Uint8Array(buf, 4, n)));
    t = taskByKey.get(head.task);
    bytes = new Uint8Array(buf, 4 + n);

    if(!Number.isInteger(head.id)) throw new Error('bad request');
    if(!t) throw new Error('unknown task');
    if(!bytes.length && t.accepts != 'midi') throw new Error('no file');
    if(bytes.length > (t.accepts == 'midi' ? limits.maxMidiKB * 1024 : limits.maxUploadMB * 1048576)) throw new Error(t.accepts == 'midi' ? `MIDI files up to ${limits.maxMidiKB} KB, please` : `files up to ${limits.maxUploadMB} MB, please`);

    chosen = (Array.isArray(head.models) ? head.models : []).slice(0, limits.maxSweep).map(k => registry.get(k));

    if(!chosen.length || chosen.some(m => !m || !m.kinds.includes(t.key))) throw new Error('pick models that can do this task');
    if(ws.data.busy) throw new Error('one file at a time');
    if(!allow('job', ws.data.ip, limits.perMinute, 60000)) throw new Error('too many requests, try again in a minute');
    if(queued >= limits.maxQueue) throw new Error('the server is busy, try again in a moment');
  } catch(e) {
    return send(ws, { id: head && Number.isInteger(head.id) ? head.id : 0, error: e.message });
  }

  const id = head.id;
  const options = head.options && typeof head.options == 'object' ? head.options : {};

  ws.data.busy = true;
  queued++;
  send(ws, { id, status: 'queued' });

  chain = chain.then(async () => {
    const t0 = performance.now();
    let file = null;

    try {
      const input = {};

      if(t.accepts == 'audio') {
        file = path.join(opt.tmp, `${Date.now()}-${Math.random().toString(36).slice(2)}.${audioExt(bytes)}`);
        fs.writeFileSync(file, bytes);
        input.file = file;
      } else if(t.accepts == 'midi') {
        if(bytes.length) {
          if(String.fromCharCode(...bytes.subarray(0, 4)) != 'MThd') throw new Error('that is not a MIDI file');

          file = path.join(opt.tmp, `${Date.now()}-${Math.random().toString(36).slice(2)}.mid`);
          fs.writeFileSync(file, bytes);
          input.mid = file;
        }
      } else input.img = toPicture(bytes);

      for(const m of chosen) {
        const t1 = performance.now();

        send(ws, { id, status: loaded.has(m.key) ? 'running' : 'loading', model: m.key });

        try {
          const ctx = { progress: text => send(ws, { id, status: 'running', model: m.key, detail: text }) };
          const { result, png, files = [] } = await runModel(t.key, m, input, options, ctx);

          if(png) sendBinary(ws, { id, model: m.key, kind: 'png' }, png);

          for(const f of files) sendBinary(ws, { id, model: m.key, kind: f.kind, mime: f.mime }, f.body);

          send(ws, { id, model: m.key, result, ms: Math.round(performance.now() - t1) });
          log(ws.data.ip, t.key, m.key, bytes.length, 'bytes', Math.round(performance.now() - t1), 'ms');
        } catch(e) {
          log(ws.data.ip, t.key, m.key, 'failed:', e.message.split('\n')[0]);
          send(ws, { id, model: m.key, error: plain(e) });
        }
      }

      send(ws, { id, done: true, ms: Math.round(performance.now() - t0) });
    } catch(e) {
      log(ws.data.ip, t.key, 'failed:', e.message.split('\n')[0]);
      send(ws, { id, error: plain(e) });
    } finally {
      if(file) {
        try {
          fs.unlinkSync(file);
        } catch(e) {}
      }

      queued--;
      ws.data.busy = false;
    }
  });
}

/* ------------------------------------------------------------ control messages */

async function control(ws, text) {
  let m;

  try {
    m = JSON.parse(text);
  } catch(e) {
    return send(ws, { id: 0, error: 'bad request' });
  }

  const id = m.id;

  try {
    if(m.op == 'tasks')
      return send(ws, { id, ort: ort.version, providers: ort.providers, downloads: !!config.downloads, limits: { maxUploadMB: limits.maxUploadMB, maxSweep: limits.maxSweep, maxModelMB: limits.maxModelMB, maxEvents: limits.maxEvents, maxMidiKB: limits.maxMidiKB }, tasks: offered().map(t => ({ key: t.key, title: t.title, accepts: t.accepts, optional: !!t.optional, searchable: !!t.search })) });

    if(m.op == 'models') return send(ws, { id, models: [...registry.values()].map(describeModel) });

    if(m.op == 'search') {
      if(!config.downloads) throw new Error('adding models is switched off on this server');
      if(!taskByKey.get(m.task)?.search) throw new Error('unknown task');
      if(!allow('search', ws.data.ip, limits.searchesPerMinute, 60000)) throw new Error('too many searches, try again in a minute');

      return send(ws, { id, hits: (await searchHub(String(m.q || '').slice(0, 80).trim(), m.task)).map(h => ({ ...h, installed: registry.has(keyOf(h.repo, h.file)) })) });
    }

    if(m.op == 'get') {
      if(ws.data.busy) throw new Error('one thing at a time');

      ws.data.busy = true;

      try {
        return send(ws, { id, model: await addModel(ws, id, m.repo, m.file) });
      } finally {
        ws.data.busy = false;
      }
    }

    send(ws, { id, error: 'unknown op' });
  } catch(e) {
    log(ws.data.ip, m.op, 'failed:', e.message.split('\n')[0]);
    send(ws, { id, error: /^(adding|that |this |models |too many|one thing|unknown)/.test(e.message) ? e.message : 'that did not work' });
  }
}

/* @returns {string} the client address as nginx passes it */
const clientIp = req => (req.headers.get('x-real-ip') || req.headers.get('x-forwarded-for') || '').split(',')[0].trim() || 'local';

const server = Bun.serve({
  port: +opt.port,
  hostname: opt.host,
  fetch(req, srv) {
    const url = new URL(req.url);

    if(req.headers.get('upgrade') == 'websocket') {
      const origin = req.headers.get('origin');

      if(origin && !origins.has(origin) && !opt.local) return new Response('origin not allowed', { status: 403 });
      if(srv.upgrade(req, { data: { ip: clientIp(req), busy: false } })) return;

      return new Response('upgrade failed', { status: 400 });
    }

    if(url.pathname == '/health') return Response.json({ ok: true, ort: ort.version, models: registry.size, tasks: offered().map(t => t.key), queued });
    if(url.pathname == '/' || url.pathname == '/play.html') return fs.existsSync(here + 'play.html') ? new Response(fs.readFileSync(here + 'play.html'), { headers: { 'content-type': 'text/html; charset=utf-8' } }) : new Response('play.html is missing', { status: 404 });

    return new Response('not found', { status: 404 });
  },
  websocket: {
    open(ws) {
      log(ws.data.ip, 'connected');
    },
    message(ws, data) {
      if(typeof data == 'string') control(ws, data);
      else job(ws, data instanceof ArrayBuffer ? data : data.buffer);
    },
    close(ws) {
      log(ws.data.ip, 'closed');
    }
  }
});

/* the URLs a browser can be pointed to: a wildcard address means every interface, so name this machine's addresses */
function pageUrls(host, port) {
  const url = h => `http://${h.includes(':') ? `[${h}]` : h}:${port}/`;

  if(host != '0.0.0.0' && host != '::') return [url(host)];

  const urls = [url('localhost')];

  try {
    /* execSync gives no output back on this qjsm: the shell writes it to a file */
    const file = path.join(opt.tmp, 'addresses');

    execSync(`hostname -I > '${file}' 2>/dev/null`);

    for(const a of fs.readFileSync(file, 'utf8').split(/\s+/).filter(Boolean)) urls.push(url(a));

    fs.unlinkSync(file);
  } catch(e) {}

  return urls;
}

log(`ort-playground (ONNX Runtime ${ort.version}, ${config.tasks.length} tasks)`);
log(`open in a web browser: ${pageUrls(opt.host, server.port).join('   ')}`);

/* a weights file of ours (config "weights": a path from the working directory, else from the install) */
function weightsPath(w) {
  return [w, path.join(here, '../..', w)].find(p => fs.existsSync(p));
}

/* a model that is not a Hub download: an .onnx of ours, the MIDI composer (two files, a runner), the synth matcher (.nnw) */
async function registerLocal(c) {
  if(c.runner && !music) throw new Error('the music modules did not load');

  if(c.runner == 'midi-model') {
    const dir = path.join(opt.models, c.repo.replace('/', '--'));

    if(!music.modelFiles(dir)) {
      if(!opt.music) return log('not offered (start with --music to download it, 940 MB):', c.repo);

      for(const file of c.files) await download(c.repo, { file, out: opt.models });
    }

    if(!music.findSoundfont()) throw new Error('no General MIDI soundfont for fluidsynth (set $SOUNDFONT)');

    execSync('command -v fluidsynth > /dev/null');

    const f = music.modelFiles(dir);
    const m = { key: c.repo, repo: c.repo, file: '', runner: c.runner, dir, size: fs.statSync(f.base).size + fs.statSync(f.token).size, used: Date.now(), curated: true, about: c.about, kinds: [c.task] };

    registry.set(m.key, m);

    return m;
  }

  const w = weightsPath(c.weights);

  if(!w) return log('not offered, no weights file:', c.key || c.weights);

  const m = { key: c.key || c.weights, repo: c.key || c.weights, file: path.basename(w), path: w, weights: w, runner: c.runner, size: fs.statSync(w).size, used: Date.now(), curated: true, own: true, about: c.about };

  registry.set(m.key, m);

  if(c.runner == 'synth-params') m.kinds = [c.task];
  else m.kinds = kindsOf(modelOf(m));

  return m;
}

/* the curated models are fetched now so the first visitor does not wait on the Hub; models added earlier come back from the index */
for(const c of config.models) {
  try {
    if(c.runner || c.weights) {
      const m = await registerLocal(c);

      if(m) log('model ready:', m.key, m.kinds.join(','));

      continue;
    }

    await download(c.repo, { file: c.file, out: opt.models });

    const m = register(c.repo, c.file, { curated: true, about: c.about });

    log('model ready:', m.key, m.kinds.join(','));
  } catch(e) {
    log('model NOT ready:', c.repo || c.key || c.weights, e.message.split('\n')[0]);
  }
}

try {
  for(const [key, e] of Object.entries(JSON.parse(fs.readFileSync(indexFile, 'utf8')))) {
    if(registry.has(key)) continue;

    try {
      const m = register(e.repo, e.file, { used: e.used });

      loaded.get(m.key)?.session.release();
      loaded.delete(m.key);
      log('model restored:', m.key, m.kinds.join(','));
    } catch(err) {
      log('model lost:', key);
    }
  }
} catch(e) {}
