/*
 * unmask-narration.js - pull the narration (or singing) out of music with htdemucs_ft on ort.so.
 *
 * one time (python with torch, demucs, onnx, onnxscript; downloads the weights, writes about 1.2 GB):
 *   qjsm lab/ort-shell.js
 *     ort> .weights separation
 * then:
 *   qjsm examples/unmask-narration.js talk.m4a
 *
 * writes talk.narration.wav, talk.no-narration.wav (drums + bass + other) and talk.other.wav
 *
 * options:
 *   -o, --out PREFIX    output prefix, default the input without its extension
 *   --only A,B          of narration, no-narration, other (fewer models are run)
 *   --shifts N          random time shifts averaged, default 1; 4 is slightly better, 4 times slower
 *   --overlap F         of the 7.8 s segments, default 0.25; 0.5 is slightly better
 *   --seed N            of the shifts, default 0
 *   --models DIR        weights directory, default $ORT_WEIGHTS_DIR or models
 *   --cpu               do not use CUDA even when ONNX Runtime has it
 *   --threads N         ONNX Runtime threads
 */
import * as std from 'std';
import { providers } from 'ort';
import { decode, writeWav } from '../lab/pcm.js';
import { requireModels, weightsDir } from '../lab/weights.js';
import { separate, RATE } from '../lab/separate.js';

const USAGE = 'usage: qjsm examples/unmask-narration.js [options] FILE\n\noptions:\n  -o, --out PREFIX    output prefix, default the input without its extension\n  --only A,B          of narration, no-narration, other (fewer models are run)\n  --shifts N          random time shifts averaged, default 1; 4 is slightly better, 4 times slower\n  --overlap F         of the 7.8 s segments, default 0.25; 0.5 is slightly better\n  --seed N            of the shifts, default 0\n  --models DIR        weights directory, default $ORT_WEIGHTS_DIR or models\n  --cpu               do not use CUDA even when ONNX Runtime has it\n  --threads N         ONNX Runtime threads';

/* output name => the sources that add up to it */
const OUTPUTS = {
  narration: ['vocals'],
  'no-narration': ['drums', 'bass', 'other'],
  other: ['other'],
};

function parse(args) {
  const o = { only: Object.keys(OUTPUTS), shifts: 1, overlap: 0.25, seed: 0, models: weightsDir(), cpu: false };

  for(let i = 0; i < args.length; i++) {
    const a = args[i];

    if(a == '-h' || a == '--help') return null;
    else if(a == '-o' || a == '--out') o.out = args[++i];
    else if(a == '--only') o.only = args[++i].split(',');
    else if(a == '--shifts') o.shifts = Number(args[++i]);
    else if(a == '--overlap') o.overlap = Number(args[++i]);
    else if(a == '--seed') o.seed = Number(args[++i]);
    else if(a == '--models') o.models = args[++i];
    else if(a == '--threads') o.threads = Number(args[++i]);
    else if(a == '--cpu') o.cpu = true;
    else if(a.startsWith('-') || o.file) throw new Error(`unknown argument ${a}`);
    else o.file = a;
  }

  if(!o.file) return null;

  if(o.only.some(n => !OUTPUTS[n])) throw new Error(`--only takes ${Object.keys(OUTPUTS).join(', ')}`);

  if(!Number.isInteger(o.shifts) || o.shifts < 0 || !(o.overlap >= 0 && o.overlap < 1)) throw new Error('bad --shifts or --overlap');

  return o;
}

function main(args) {
  const o = parse(args);

  if(!o) {
    console.log(USAGE);

    return 1;
  }

  const sources = [...new Set(o.only.flatMap(n => OUTPUTS[n]))];
  const models = requireModels('separation', sources.map(s => `${s}.onnx`), o.models);
  const cuda = !o.cpu && providers.includes('CUDAExecutionProvider');
  const session = { providers: cuda ? ['cuda'] : [], intraOpThreads: o.threads ?? 0, logLevel: 'error' };
  const prefix = o.out ?? o.file.replace(/\.[^./]*$/, '');
  const mix = decode(o.file, RATE, 2);
  const t0 = Date.now();

  const result = separate(mix, models, {
    ...o,
    sources,
    session,
    progress: (done, total, name) => {
      std.err.puts(`\r${name} ${done}/${total}, ${((Date.now() - t0) / 1000).toFixed(0)} s   `);
      std.err.flush();
    },
  });

  std.err.puts('\n');

  for(const name of o.only) {
    const sum = [0, 1].map(c => new Float32Array(mix[0].length));

    for(const s of OUTPUTS[name]) for(let c = 0; c < 2; c++) for(let i = 0; i < sum[c].length; i++) sum[c][i] += result[s][c][i];

    writeWav(`${prefix}.${name}.wav`, sum, RATE);
    console.log(`wrote ${prefix}.${name}.wav`);
  }

  return 0;
}

try {
  std.exit(main(scriptArgs.slice(1)));
} catch(e) {
  std.err.puts(`unmask-narration: ${e.message}\n`);
  std.exit(1);
}
