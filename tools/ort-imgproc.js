#!/usr/bin/env qjsm
/*
 * ort-imgproc: opencv-imgproc with an ONNX Runtime backend for the cutout matte.
 *
 * A drop-in for WB_IMGPROC (installed as bin/ort-imgproc by qjs-ort) (same command line, same ndjson on stdout). `cutout` with an RMBG model
 * (RMBG-1.4, RMBG-2.0 and their quantized variants) runs the model with qjs-ort, writes the matte as a
 * 16 bit png and lets `opencv-imgproc cutout --matte` do everything else (refine, subjects, edge colour,
 * outlines, phases, files), so the result is the one of the opencv backend with a better matte. Every
 * other command, and `cutout` with u2netp, is passed through to opencv-imgproc unchanged.
 *
 *   ort-imgproc.js cutout --in FILE --out FILE [--quality fast|normal|accurate | --dnn-model NAME] ...
 *
 * --quality is the choice a user makes, --dnn-model names a model:
 *
 *   fast      u2netp      320 px, 0.2 s, Apache-2.0
 *   normal    rmbg-1.4    1024 px, about 10 s on a cpu, bria non-commercial licence
 *   accurate  rmbg-1.4    the same net: RMBG-2.0 is a few percent sharper but 5 times slower on the cpu and does not
 *             fit in the free video memory of the 8 GB card, so it is only used when named (--dnn-model rmbg-2.0
 *             or WB_QUALITY_ACCURATE=rmbg-2.0)
 *
 * rmbg-<1.4|2.0>[-<variant>] with variant fp16, quantized, int8, uint8, q4, q4f16 or bnb4 names a file variant
 WB_QUALITY_FAST, _NORMAL and _ACCURATE
 * override the three names. Weights are looked up in the models directory (--models-dir or WB_MODELS_DIR, else ~/.local/share/opencv-imgproc/models, then ~/.local/share/qjs-ort/models) as
 * briaai--RMBG-<v>/onnx/model[_variant].onnx (what `ort-shell .download` writes) or rmbg-<v>[-variant].onnx.
 *
 * WB_ORT_PROVIDER picks the execution provider: auto (default, cuda when the library has it and the session loads,
 * else cpu), cuda or cpu. The RMBG exports only run at 1024 x 1024 (their attention reshapes fail at 768 or 896), so there is no
 * smaller input size.
 *
 * WB_OPENCV_IMGPROC names the opencv tool (default opencv-imgproc). Needs the ort and opencv modules.
 *
 * RMBG-2.0 on the cpu peaks at about 8.4 GB resident (measured). When less than that plus 10 % of the machine's memory is
 * available, the run fails at once with E_MEMORY (exit 9) instead of being ended by the out-of-memory killer (earlyoom and
 * systemd-oomd send SIGTERM, which shows as exit 143 without a result line). WB_ORT_MEMCHECK=0 turns the check off.
 *
 * serve [--preload MODEL]: a long-running process that keeps the sessions loaded, so a cutout does not pay the model load,
 * the CUDA start-up and the first-run kernels again (about 3.4 s cold against 0.1 s warm for RMBG-1.4 on a GPU). It reads
 * one json request per line on stdin and answers on stdout, one request at a time, in order:
 *
 *   {"id": "7", "args": ["cutout", "--in", "a.jpg", "--out", "cut.png", "--quality", "normal", "--progress"]}
 *
 * every line the tool prints for the request (progress events, the last `result` event, errors) is one json object with
 * "id": "7" added; a request that fails gives {"id": "7", "event": "result", "ok": false, "error": {...}} and the server
 * goes on. At start it prints {"event": "ready", "pid": N, "providers": [...], "preloaded": "rmbg-1.4"|null}; --preload
 * (a model name or a quality) loads that model and runs it once so the first request is warm. Stdin closing ends the
 * server. WB_ORT_KEEP (default 2) is how many sessions stay loaded; they hold their video memory until the process ends.
 */
import * as cv from 'opencv';
import * as fs from 'fs';
import * as os from 'os';
import * as std from 'std';
import * as ort from 'ort';

const { Session, Tensor } = ort;

const OPENCV = std.getenv('WB_OPENCV_IMGPROC') || 'opencv-imgproc';
const VARIANTS = { fp16: '_fp16', quantized: '_quantized', int8: '_int8', uint8: '_uint8', q4: '_q4', q4f16: '_q4f16', bnb4: '_bnb4' };

// preprocessing of each RMBG generation (their preprocessor_config.json), input is rgb 0..1
const SPECS = {
  '1.4': { dir: 'briaai--RMBG-1.4', size: 1024, mean: [0.5, 0.5, 0.5], std: [1, 1, 1], normalise: true },
  // cpuPeakMb: the peak resident size of one run on the cpu (measured: 8360140 and 8464680 KB for model_quantized)
  '2.0': { dir: 'briaai--RMBG-2.0', size: 1024, mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225], normalise: false, cpuPeakMb: 8500 },
};

const QUALITY = {
  fast: std.getenv('WB_QUALITY_FAST') || 'u2netp',
  normal: std.getenv('WB_QUALITY_NORMAL') || 'rmbg-1.4',
  accurate: std.getenv('WB_QUALITY_ACCURATE') || 'rmbg-1.4',
};

// a request that cannot go on: becomes the result event, the exit code of a one-shot run
class Fail extends Error {
  constructor(code, exit, message, detail) {
    super(message);
    Object.assign(this, { code, exit, detail });
  }
}

const fail = (code, exit, message, detail) => {
  throw new Fail(code, exit, message, detail);
};

function log(level, message) {
  std.err.puts(JSON.stringify({ event: 'log', level, message }) + '\n');
  std.err.flush();
}

// the arguments after the command, as opencv-imgproc parses them
function parse(argv) {
  const opts = {};
  const rest = [];

  for(let i = 0; i < argv.length; i++) {
    if(!argv[i].startsWith('--')) rest.push(argv[i]);
    else {
      const [k, v] = argv[i].slice(2).split(/=(.*)/s);

      if(k == 'progress') opts.progress = true;
      else opts[k] = v ?? argv[++i];
    }
  }

  return { cmd: rest[0], opts };
}

// the file of a model name, or undefined
function find(name, dirs) {
  const m = /^rmbg(?:-(1\.4|2\.0))?(?:-(\w+))?$/.exec(name);

  if(!m) return;

  const ver = m[1] ?? '1.4';
  const variant = m[2];

  if(m[2] && !(m[2] in VARIANTS)) return;

  const suffix = variant ? VARIANTS[variant] : '';
  const list = dirs.flatMap(dir => [`${dir}/${SPECS[ver].dir}/onnx/model${suffix}.onnx`, `${dir}/rmbg-${ver}${variant ? '-' + variant : ''}.onnx`]);
  const file = list.find(f => os.stat(f)[1] == 0);

  return file && { file, ver, spec: SPECS[ver] };
}

// the directories searched for weights: the named one only, else the opencv-imgproc one, then the qjs-ort one
// (what `ort-shell .download --out ~/.local/share/qjs-ort/models` fills, or a symlink to a models/ checkout)
function modelsDirs(opts) {
  const named = opts['models-dir'] || std.getenv('WB_MODELS_DIR');
  const home = std.getenv('HOME');

  return named ? [named] : [`${home}/.local/share/opencv-imgproc/models`, `${home}/.local/share/qjs-ort/models`];
}

/* sessions: opened on demand, kept (the newest WB_ORT_KEEP of them) in serve mode, released after the run otherwise */

const sessions = new Map();
const keep = Math.max(1, Number(std.getenv('WB_ORT_KEEP') || 2));
let serving = false;

// a session on the wanted provider, cpu when that fails (no CUDA build, no memory left on the card)
function open(file, wanted) {
  const cuda = (wanted == 'cuda' || wanted == 'auto') && ort.providers.includes('CUDAExecutionProvider');

  if(wanted == 'cuda' && !cuda) fail('E_MODEL', 8, 'this onnxruntime has no CUDA provider');

  if(cuda)
    try {
      return { session: new Session(file, { providers: ['cuda'] }), provider: 'cuda' };
    } catch(e) {
      if(wanted == 'cuda') fail('E_MODEL', 8, 'cuda session failed: ' + e.message);

      log('warn', 'cuda session failed, using the cpu: ' + String(e.message).split('\n')[0]);
    }

  return { session: new Session(file), provider: 'cpu' };
}

function acquire(file, wanted) {
  const key = file + '|' + wanted;
  let entry = sessions.get(key);

  if(entry) {
    sessions.delete(key);
    sessions.set(key, entry);

    return entry;
  }

  entry = { key, ...open(file, wanted) };
  sessions.set(key, entry);

  for(const [k, old] of sessions) {
    if(sessions.size <= keep) break;

    old.session.release();
    sessions.delete(k);
  }

  return entry;
}

// the entry after a failed run on the card: the same model on the cpu
function downgrade(entry, file) {
  entry.session.release();
  entry.session = new Session(file);
  entry.provider = 'cpu';
}

function release(entry) {
  if(serving) return;

  entry.session.release();
  sessions.delete(entry.key);
}

// the input of the net: rgb, resized to its size, (x / 255 - mean) / std, planar. The arithmetic is done by opencv, a
// loop over the 3 million values in qjs takes a second
function preprocess(img, spec) {
  const n = spec.size;
  const blob = cv.blobFromImage(img, 1 / 255, new cv.Size(n, n), new cv.Scalar(...spec.mean.map(m => m * 255)), true, false);
  const data = blob.data32F.slice();

  for(let c = 0; c < 3; c++) {
    if(spec.std[c] == 1) continue;

    const plane = new cv.Mat(n, n, cv.CV_32F, data.buffer.slice(c * n * n * 4, (c + 1) * n * n * 4));

    plane.convertTo(plane, cv.CV_32F, 1 / spec.std[c], 0);
    data.set(plane.data32F, c * n * n);
  }

  return data;
}

// the probability map of the net as a CV_32F Mat in 0..1: a net that ends in logits is squashed (sigmoid), one that
// ends in a sigmoid is stretched to its own range when the model asks for it (RMBG-1.4)
function toMatte(t, spec) {
  const [h, w] = t.dims.slice(-2);
  const m = new cv.Mat(h, w, cv.CV_32F, t.data.slice().buffer);
  const { minVal: lo, maxVal: hi } = cv.minMaxLoc(m);

  if(lo < 0 || hi > 1) {
    const e = new cv.Mat();

    m.convertTo(e, cv.CV_32F, -1, 0);
    cv.exp(e, e);
    e.convertTo(e, cv.CV_32F, 1, 1);
    cv.pow(e, -1, m);
  } else if(spec.normalise) {
    const r = Math.max(hi - lo, 1e-6);

    m.convertTo(m, cv.CV_32F, 1 / r, -lo / r);
  }

  return m;
}

// MemAvailable and MemTotal of /proc/meminfo in MB, or null
function memInfo() {
  const f = std.open('/proc/meminfo', 'r');
  const text = f ? f.readAsString() : '';
  const get = k => new RegExp(`^${k}:\\s+(\\d+) kB`, 'm').exec(text)?.[1] / 1024;

  f?.close();

  return get('MemAvailable') ? { available: get('MemAvailable'), total: get('MemTotal') } : null;
}

// a run of a model that needs gigabytes on the cpu is refused when the machine does not have them free: the out-of-memory
// killer (earlyoom, systemd-oomd) would end the process with SIGTERM (exit 143) and no result line half way through.
// earlyoom acts at 10 % free, so that much stays untouched. WB_ORT_MEMCHECK=0 turns the check off.
function needMemory(spec, entry) {
  const mem = spec.cpuPeakMb && entry.provider == 'cpu' && std.getenv('WB_ORT_MEMCHECK') != '0' ? memInfo() : null;

  if(!mem) return;

  const need = spec.cpuPeakMb + mem.total * 0.1;

  if(mem.available < need) {
    release(entry);
    fail('E_MEMORY', 9, `not enough free memory for this model on the cpu: ${Math.round(mem.available)} MB available, ${Math.round(need)} MB needed`, { availableMb: Math.round(mem.available), neededMb: Math.round(need) });
  }
}

// the matte of the model at its own resolution, CV_32F in 0..1. img: a decoded photo, or null for a warm-up run
function matte(found, img) {
  const { spec } = found;
  const wanted = std.getenv('WB_ORT_PROVIDER') || 'auto';
  const t0 = Date.now();
  const entry = acquire(found.file, wanted);
  const tLoad = Date.now() - t0;
  const n = spec.size;

  needMemory(spec, entry);

  const data = img ? preprocess(img, spec) : new Float32Array(3 * n * n);
  const { session } = entry;
  const half = session.inputs[0].type == 'float16';
  const feed = () => ({ [entry.session.inputNames[0]]: new Tensor(half ? 'float16' : 'float32', half ? Float16Array.from(data) : data, [1, 3, n, n]) });
  let out;
  let tRun = Date.now();

  try {
    out = entry.session.run(feed());
  } catch(e) {
    // the card ran out of memory half way
    if(entry.provider != 'cuda' || wanted == 'cuda') {
      release(entry);
      throw e;
    }

    log('warn', 'cuda run failed, using the cpu: ' + String(e.message).split('\n')[0]);
    downgrade(entry, found.file);
    needMemory(spec, entry);
    out = entry.session.run(feed());
  }

  const result = toMatte(out[entry.session.outputNames[0]], spec);

  tRun = Date.now() - tRun;
  log('info', `${found.file.replace(/.*\//, '')} on ${entry.provider} at ${n}x${n}: ${Date.now() - t0} ms (load ${tLoad}, run ${tRun})${img ? '' : ', warm-up'}`);
  release(entry);

  return result;
}

// run a child with its stdout read line by line, returns the exit code
function run(argv, onLine) {
  const [r, w] = os.pipe();
  const pid = os.exec(argv, { block: false, stdout: w, usePath: true });

  os.close(w);

  const f = std.fdopen(r, 'r');
  let line;

  while((line = f.getline()) !== null) onLine(line);

  f.close();

  return os.waitpid(pid, 0)[1] >> 8;
}

// the model a request wants: { found, name } with found undefined for a model of opencv-imgproc (u2netp)
function choose(cmd, opts) {
  const quality = opts.quality;
  let name = opts['dnn-model'] ?? (quality ? QUALITY[quality] : undefined);
  let found;

  if(quality && !QUALITY[quality]) fail('E_USAGE', 2, '--quality must be fast, normal or accurate');

  // the explicit model must exist; a quality falls back towards the faster ones
  if(cmd == 'cutout' && name && name != 'u2netp') {
    const chain = opts['dnn-model'] ? [name] : [name, QUALITY.normal, QUALITY.fast];

    for(const n of chain) {
      if(n == 'u2netp') break;

      if((found = find(n, modelsDirs(opts)))) {
        name = n;
        break;
      }

      if(opts['dnn-model'] && /^rmbg/.test(n)) fail('E_MODEL', 8, 'model file missing for ' + n, { modelsDirs: modelsDirs(opts) });
    }

    if(!found) name = 'u2netp';
  }

  return { found, name };
}

let serial = 0;

// one request: args as on the command line, out(line) takes every line to print. Returns the exit code
function handle(args, out, id) {
  const send = obj => out(JSON.stringify(id === undefined ? obj : { id, ...obj }));
  let tmp;

  try {
    const { cmd, opts } = parse(args);
    const { found, name } = choose(cmd, opts);
    const passthrough = args.filter((a, i) => a != '--quality' && args[i - 1] != '--quality' && !a.startsWith('--quality=') && a != '--dnn-model' && args[i - 1] != '--dnn-model');
    const rest = passthrough;

    if(found) {
      tmp = `${std.getenv('TMPDIR') || '/tmp'}/ort-imgproc-${Date.now()}-${serial++}-matte.png`;

      if(opts.progress) send({ event: 'progress', command: 'cutout', stage: 'model', message: 'running ' + name, percent: 1 });

      const img = cv.imdecode(new Uint8Array(fs.readFileSync(opts.in ?? fail('E_USAGE', 2, 'missing --in'))), cv.IMREAD_COLOR);

      if(!img || img.empty()) fail('E_INPUT', 3, 'cannot decode ' + opts.in);

      const u16 = new cv.Mat();

      matte(found, img).convertTo(u16, cv.CV_16U, 65535);
      cv.imwrite(tmp, u16);
      rest.push('--matte', tmp, '--dnn-model', name);
    } else if(name) rest.push('--dnn-model', name);

    // the progress of the opencv tool fills 20..100 %, the model run has the first 20
    return run([OPENCV, ...rest], line => {
      let ev;

      try {
        ev = JSON.parse(line);
      } catch(e) {}

      if(!ev) send({ event: 'log', level: 'info', message: line });
      else {
        if(found && opts.progress && ev.event == 'progress' && typeof ev.percent == 'number') ev.percent = Math.round(20 + ev.percent * 0.8);

        send(ev);
      }
    });
  } catch(e) {
    const known = e instanceof Fail;

    send({ event: 'result', ok: false, error: { code: known ? e.code : 'E_INTERNAL', message: e.message, detail: e.detail } });

    if(!known) log('error', e.stack ?? String(e));

    return known ? e.exit : 70;
  } finally {
    if(tmp) os.remove(tmp);
  }
}

const stdout = line => {
  std.out.puts(line + '\n');
  std.out.flush();
};

function serve(opts) {
  let preloaded = null;

  serving = true;

  if(opts.preload)
    try {
      const { found, name } = choose('cutout', { quality: QUALITY[opts.preload] ? opts.preload : undefined, 'dnn-model': QUALITY[opts.preload] ? undefined : opts.preload, 'models-dir': opts['models-dir'] });

      if(found) {
        matte(found, null);
        preloaded = name;
      }
    } catch(e) {
      log('error', 'preload failed: ' + e.message);
    }

  stdout(JSON.stringify({ event: 'ready', pid: os.getpid?.() ?? null, providers: ort.providers, preloaded }));

  let line;

  while((line = std.in.getline()) !== null) {
    let req;

    if(!line.trim()) continue;

    try {
      req = JSON.parse(line);

      if(!Array.isArray(req.args) || !req.args.every(a => typeof a == 'string')) throw new Error('args must be an array of strings');
    } catch(e) {
      stdout(JSON.stringify({ id: req?.id, event: 'result', ok: false, error: { code: 'E_USAGE', message: 'bad request line: ' + e.message } }));
      continue;
    }

    handle(req.args, stdout, req.id ?? null);
  }

  return 0;
}

function main() {
  const args = scriptArgs.slice(1);

  if(args[0] == 'serve') return serve(parse(args.slice(1)).opts);

  const code = handle(args, stdout);

  for(const entry of [...sessions.values()]) release(entry);

  return code;
}

std.exit(main());
