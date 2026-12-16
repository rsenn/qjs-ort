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
 * override the three names. Weights are looked up in the models directory (--models-dir, WB_MODELS_DIR) as
 * briaai--RMBG-<v>/onnx/model[_variant].onnx (what `ort-shell .download` writes) or rmbg-<v>[-variant].onnx.
 *
 * WB_ORT_PROVIDER picks the execution provider: auto (default, cuda when the library has it and the session loads,
 * else cpu), cuda or cpu. The RMBG exports only run at 1024 x 1024 (their attention reshapes fail at 768 or 896), so there is no
 * smaller input size.
 *
 * WB_OPENCV_IMGPROC names the opencv tool (default opencv-imgproc). Needs the ort and opencv modules.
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
  '2.0': { dir: 'briaai--RMBG-2.0', size: 1024, mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225], normalise: false },
};

const QUALITY = {
  fast: std.getenv('WB_QUALITY_FAST') || 'u2netp',
  normal: std.getenv('WB_QUALITY_NORMAL') || 'rmbg-1.4',
  accurate: std.getenv('WB_QUALITY_ACCURATE') || 'rmbg-1.4',
};

const emit = (obj, file = std.out) => {
  file.puts(JSON.stringify(obj) + '\n');
  file.flush();
};

const fail = (code, exit, message, detail) => {
  emit({ event: 'result', ok: false, error: { code, message, detail } });
  std.exit(exit);
};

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
function find(name, dir) {
  const m = /^rmbg(?:-(1\.4|2\.0))?(?:-(\w+))?$/.exec(name);

  if(!m) return;

  const ver = m[1] ?? '1.4';
  const variant = m[2];

  if(m[2] && !(m[2] in VARIANTS)) return;

  const suffix = variant ? VARIANTS[variant] : '';
  const list = [`${dir}/${SPECS[ver].dir}/onnx/model${suffix}.onnx`, `${dir}/rmbg-${ver}${variant ? '-' + variant : ''}.onnx`];
  const file = list.find(f => os.stat(f)[1] == 0);

  return file && { file, ver, spec: SPECS[ver] };
}

function modelsDir(opts) {
  return opts['models-dir'] || std.getenv('WB_MODELS_DIR') || `${std.getenv('HOME')}/.local/share/opencv-imgproc/models`;
}

// the matte of the model at its own resolution, CV_32F in 0..1
function log(level, message) {
  std.err.puts(JSON.stringify({ event: 'log', level, message }) + '\n');
  std.err.flush();
}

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

function matte(found, file) {
  const { spec } = found;
  const wanted = std.getenv('WB_ORT_PROVIDER') || 'auto';
  const t0 = Date.now();
  let { session, provider } = open(found.file, wanted);
  const tLoad = Date.now() - t0;
  const img = cv.imdecode(new Uint8Array(fs.readFileSync(file)), cv.IMREAD_COLOR);

  if(!img || img.empty()) fail('E_INPUT', 3, 'cannot decode ' + file);

  const n = spec.size;
  const blob = cv.blobFromImage(img, 1 / 255, new cv.Size(n, n), new cv.Scalar(0, 0, 0), true, false);
  const data = blob.data32F.slice();

  for(let c = 0; c < 3; c++) for(let i = c * n * n, e = i + n * n; i < e; i++) data[i] = (data[i] - spec.mean[c]) / spec.std[c];

  const half = session.inputs[0].type == 'float16';
  const feed = () => ({ [session.inputNames[0]]: new Tensor(half ? 'float16' : 'float32', half ? Float16Array.from(data) : data, [1, 3, n, n]) });
  let out;
  let tRun = Date.now();

  try {
    out = session.run(feed());
  } catch(e) {
    // the card ran out of memory half way: the same model on the cpu
    if(provider != 'cuda' || wanted == 'cuda') throw e;

    log('warn', 'cuda run failed, using the cpu: ' + String(e.message).split('\n')[0]);
    session.release();
    ({ session, provider } = { session: new Session(found.file), provider: 'cpu' });
    out = session.run(feed());
  }

  const t = out[session.outputNames[0]];
  const [h, w] = t.dims.slice(-2);
  const prob = Float32Array.from(t.data);
  let lo = Infinity;
  let hi = -Infinity;

  for(const v of prob) {
    if(v < lo) lo = v;
    if(v > hi) hi = v;
  }

  // a net that ends in logits is squashed, one that ends in a sigmoid is left alone
  if(lo < 0 || hi > 1) for(let i = 0; i < prob.length; i++) prob[i] = 1 / (1 + Math.exp(-prob[i]));
  else if(spec.normalise) for(let i = 0, r = Math.max(hi - lo, 1e-6); i < prob.length; i++) prob[i] = (prob[i] - lo) / r;

  tRun = Date.now() - tRun;
  session.release();
  log('info', `${found.file.replace(/.*\//, '')} on ${provider} at ${n}x${n}: ${Date.now() - t0} ms (load ${tLoad}, run ${tRun})`);

  return new cv.Mat(h, w, cv.CV_32F, prob.buffer);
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

function main() {
  const args = scriptArgs.slice(1);
  const { cmd, opts } = parse(args);
  const quality = opts.quality;
  let name = opts['dnn-model'] ?? (quality ? QUALITY[quality] : undefined);
  const passthrough = args.filter((a, i) => a != '--quality' && args[i - 1] != '--quality' && !a.startsWith('--quality='));
  let found;

  if(quality && !QUALITY[quality]) fail('E_USAGE', 2, '--quality must be fast, normal or accurate');

  // the explicit model must exist; a quality falls back towards the faster ones
  if(cmd == 'cutout' && name && name != 'u2netp') {
    const chain = opts['dnn-model'] ? [name] : [name, QUALITY.normal, QUALITY.fast];

    for(const n of chain) {
      if(n == 'u2netp') break;

      if((found = find(n, modelsDir(opts)))) {
        name = n;
        break;
      }

      if(opts['dnn-model'] && /^rmbg/.test(n)) fail('E_MODEL', 8, 'model file missing for ' + n, { modelsDir: modelsDir(opts) });
    }

    if(!found) name = 'u2netp';
  }

  const rest = passthrough.filter((a, i) => a != '--dnn-model' && passthrough[i - 1] != '--dnn-model');
  let tmp;

  if(found) {
    tmp = `${std.getenv('TMPDIR') || '/tmp'}/ort-imgproc-${os.getpid?.() ?? Date.now()}-matte.png`;

    if(opts.progress) emit({ event: 'progress', command: 'cutout', stage: 'model', message: 'running ' + name, percent: 1 });

    const m = matte(found, opts.in);
    const u16 = new cv.Mat();

    m.convertTo(u16, cv.CV_16U, 65535);
    cv.imwrite(tmp, u16);
    rest.push('--matte', tmp, '--dnn-model', name);
  } else if(name) rest.push('--dnn-model', name);

  // the progress of the opencv tool fills 20..100 %, the model run has the first 20
  const code = run([OPENCV, ...rest], line => {
    let ev;

    if(found && opts.progress)
      try {
        ev = JSON.parse(line);
      } catch(e) {}

    if(ev?.event == 'progress' && typeof ev.percent == 'number') line = JSON.stringify({ ...ev, percent: Math.round(20 + ev.percent * 0.8) });

    std.out.puts(line + '\n');
    std.out.flush();
  });

  if(tmp) os.remove(tmp);

  return code;
}

std.exit(main());
