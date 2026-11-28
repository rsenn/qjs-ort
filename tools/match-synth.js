/*
 * match-synth.js - find STK patch parameters that sound like a recording.
 *
 *   QUICKJS_MODULE_PATH=/usr/local/lib/x86_64-linux-gnu/quickjs \
 *     qjsm tools/match-synth.js <target.wav> [options]
 *
 *   --midi N      note of the target, default: detected with aubio
 *   --out FILE    write the rendering here, default: match.wav
 *   --json FILE   write the parameters here (real units), default: stdout only
 *   --gain DB     level change applied to the target, default 0
 *   --peak DB     instead: scale the target so its peak is DB dBFS
 *                 (training peaks run from -28 to +1 dBFS, median -9)
 *   --refine N   after the model's guess, search around it with CMA-ES for N
 *                 renders (nn/synths/refine.js), about 0.4 s each
 *   --random N    also render N random patches and print their distances
 *                 (median and best), to put the distance in context
 *   --diff        print where the rendering departs from the target: the mean
 *                 level difference in dB (rendering minus target) per time
 *                 quarter and per band group
 *   --model FILE  default out/synth-params.nnw
 *
 * The target is taken as one note: mixed to mono, resampled to the
 * model's rate, cut at the first sound and trimmed or padded to the
 * protocol length. Levels are absolute in the model's features and the
 * loudness depends on the parameters, so a recording at a very different
 * level matches worse: use --gain or --peak. The model predicts the parameters, the patch renders
 * them, and the log-mel distance to the target is printed.
 */
import * as std from 'std';
import { SndFile, SFM_READ, SFM_WRITE, SF_FORMAT_WAV, SF_FORMAT_PCM_16 } from 'sndfile';
import { SampleRateConverter, SRC_SINC_BEST_QUALITY } from 'samplerate';
import { AubioPitch } from 'aubio';
import { SynthParams } from '../nn/models/synth-params.js';
import { render } from '../nn/synths/stkpatch.js';
import { denormalize, sampleLabels, rng } from '../nn/synths/params.js';
import { refine } from '../nn/synths/refine.js';
import { logMel, melFilterbank } from '../nn/features.js';

const dir = new URL('..', import.meta.url).pathname;
const opt = { out: 'match.wav', model: dir + 'out/synth-params.nnw' };
const args = scriptArgs.slice(1);
let target = null;

for(let i = 0; i < args.length; i++) {
  const a = args[i];
  if(a.startsWith('--')) {
    const k = a.slice(2);
    if(k == 'diff') {
      opt.diff = true;
      continue;
    }
    if(!['midi', 'out', 'json', 'gain', 'peak', 'random', 'refine', 'model'].includes(k)) fail(`unknown option ${a}`);
    if(i + 1 >= args.length) fail(`${a} needs a value`);
    opt[k] = args[++i];
  } else if(!target) target = a;
  else fail(`unexpected argument ${a}`);
}
if(!target) fail('usage: match-synth.js <target.wav> [--midi N] [--out FILE] [--json FILE] [--gain DB] [--peak DB] [--refine N] [--random N] [--diff] [--model FILE]');

function fail(msg) {
  std.err.puts(msg + '\n');
  std.exit(1);
}

function loadFile(path) {
  const f = std.open(path, 'rb');
  if(!f) fail(`cannot open ${path}`);
  f.seek(0, std.SEEK_END);
  const n = f.tell();
  const buf = new ArrayBuffer(n);
  f.seek(0, std.SEEK_SET);
  f.read(buf, 0, n);
  f.close();
  return buf;
}

/* wav -> mono Float32Array at rate sr */
function readMono(path, sr) {
  const f = new SndFile(path, SFM_READ);
  const { channels, samplerate, frames } = f;
  const raw = new Float32Array(frames * channels);
  const got = f.read(raw, frames);
  f.close();

  let mono = new Float32Array(got);
  for(let i = 0; i < got; i++) {
    let s = 0;
    for(let c = 0; c < channels; c++) s += raw[i * channels + c];
    mono[i] = s / channels;
  }
  if(samplerate != sr) mono = SampleRateConverter.simple(mono, sr / samplerate, SRC_SINC_BEST_QUALITY, 1);
  return mono;
}

const model = SynthParams.load(loadFile(opt.model));
const { spec, features: cfg } = model;
const sr = spec.sampleRate, { duration, gate, midiMin, midiMax } = spec.protocol;
const N = Math.round(duration * sr);
const fb = melFilterbank(cfg);

/* cut at the first sound (a few ms before it), trim or pad to N */
const full = readMono(target, sr);
let peak = 0;
for(const x of full) peak = Math.max(peak, Math.abs(x));
if(peak == 0) fail(`${target} is silent`);

let start = 0;
while(start < full.length && Math.abs(full[start]) < peak * 0.01) start++;
start = Math.max(0, start - Math.round(0.005 * sr));

const note = new Float32Array(N);
note.set(full.subarray(start, start + N));

/* pitch: median of the confident frames inside the gate */
function detectMidi(x) {
  const hop = 512, p = new AubioPitch('yinfft', 2048, hop, sr), found = [];

  p.setUnit('midi');
  for(let o = 0; o + hop <= Math.round(gate * sr); o += hop) {
    const [m] = p.process(x.subarray(o, o + hop));
    if(m > 0 && p.confidence > 0.6) found.push(m);
  }
  if(!found.length) return -1;
  found.sort((a, b) => a - b);
  return Math.round(found[found.length >> 1]);
}

let midi = opt.midi !== undefined ? +opt.midi : detectMidi(note);
if(!(midi >= 0)) fail('no pitch found, give --midi N');
if(midi < midiMin || midi > midiMax) std.err.puts(`note ${midi} is outside the trained range ${midiMin}..${midiMax}\n`);

/* absolute levels: no level change unless asked */
let gainDb = 0;
if(opt.gain !== undefined) gainDb = +opt.gain;
else if(opt.peak !== undefined) {
  let pk = 0;
  for(const x of note) pk = Math.max(pk, Math.abs(x));
  gainDb = +opt.peak - 20 * Math.log10(pk);
}
const g = Math.pow(10, gainDb / 20);
for(let i = 0; i < N; i++) note[i] *= g;

const targetMel = logMel(note, cfg, fb).data;
const distance = m => {
  let d = 0;

  for(let i = 0; i < m.length; i++) d += Math.abs(m[i] - targetMel[i]);
  return d / m.length;
};
const renderLabels = l => render(denormalize(spec, l), midi, spec);
let labels = model.predict(targetMel, midi);
const guessDist = distance(logMel(renderLabels(labels), cfg, fb).data);
let refined = null;

if(opt.refine) {
  /* a patch that blows up (non-finite sample) is simply a bad candidate */
  const evaluate = l => {
    try {
      return distance(logMel(renderLabels(l), cfg, fb).data);
    } catch(e) {
      return 1e3;
    }
  };
  const t0 = Date.now();

  refined = refine({
    spec,
    start: labels,
    evaluate,
    evals: +opt.refine,
    onGeneration: g => g.generation % 5 == 0 && std.err.puts(`  generation ${g.generation}: ${g.evals} renders, best ${g.best.toFixed(2)} dB\n`)
  });
  labels = refined.labels;
  std.err.puts(`  refined in ${((Date.now() - t0) / 1000).toFixed(1)} s\n`);
}

const values = denormalize(spec, labels);
const audio = renderLabels(labels);
const mel = logMel(audio, cfg, fb).data;
const dist = distance(mel);

console.log(`${target}: note ${midi}, gain ${gainDb.toFixed(1)} dB, log-mel distance ${dist.toFixed(2)} dB`);
if(refined) console.log(`  model guess ${guessDist.toFixed(2)} dB, refined to ${dist.toFixed(2)} dB in ${refined.evals} renders`);
if(opt.diff) {
  const T = mel.length / cfg.nMels, M = cfg.nMels, q = [0, 0, 0, 0], b = [0, 0, 0, 0];
  const qn = [0, 0, 0, 0], bn = [0, 0, 0, 0];

  for(let t = 0; t < T; t++)
    for(let m = 0; m < M; m++) {
      const d = mel[t * M + m] - targetMel[t * M + m], i = Math.min(3, Math.floor((4 * t) / T)), j = Math.min(3, Math.floor((4 * m) / M));

      q[i] += d;
      qn[i]++;
      b[j] += d;
      bn[j]++;
    }
  const f = (a, n) => a.map((x, i) => (x / n[i]).toFixed(1).padStart(6)).join('');

  console.log(`  rendering minus target, dB: time quarters${f(q, qn)}   band quarters (low to high)${f(b, bn)}`);
}
if(opt.random) {
  const r = rng(4242), ds = [];

  for(let i = 0; i < +opt.random; i++)
    ds.push(distance(logMel(render(denormalize(spec, sampleLabels(spec, r)), midi, spec), cfg, fb).data));
  ds.sort((a, b) => a - b);
  console.log(`  ${ds.length} random patches: median ${ds[ds.length >> 1].toFixed(2)} dB, best ${ds[0].toFixed(2)} dB`);
}
for(const p of spec.params) {
  const v = values[p.name];
  console.log(`  ${p.name.padEnd(11)} ${p.type == 'choice' ? p.choices[v] : v.toPrecision(4) + (p.unit ? ' ' + p.unit : '')}`);
}
if(opt.json) {
  const f = std.open(opt.json, 'w');
  f.puts(JSON.stringify({ synth: spec.name, midi, params: values }, null, 2) + '\n');
  f.close();
}

const w = new SndFile(opt.out, SFM_WRITE, { samplerate: sr, channels: 1, format: SF_FORMAT_WAV | SF_FORMAT_PCM_16 });

w.write(audio, audio.length);
w.close();
console.log(`wrote ${opt.out}`);
