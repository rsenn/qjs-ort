/*
 * piano-transcribe.js - a piano recording to MIDI (notes, velocities, sustain pedal) with the ByteDance
 * high-resolution transcriber on ort.so.
 *
 * one time (python with torch, piano_transcription_inference, onnx, onnxscript; downloads 172 MB from Zenodo):
 *   qjsm lab/ort-shell.js
 *     ort> .weights piano
 * then:
 *   qjsm examples/piano-transcribe.js recital.m4a
 *
 * A piano alone works best: take the "other" stem of examples/unmask-narration.js when someone talks over it.
 *
 * options:
 *   -o, --out FILE.mid  default the input with .mid
 *   --json              also print the events as JSON on stdout
 *   --models DIR        weights directory, default $ORT_WEIGHTS_DIR or models
 *   --cpu               do not use CUDA even when ONNX Runtime has it
 *   --threads N         ONNX Runtime threads
 */
import * as std from 'std';
import { providers } from 'ort';
import { decode } from '../lab/pcm.js';
import { requireModels, weightsDir } from '../lab/weights.js';
import { transcribe, midiFile, RATE } from '../lab/transcribe.js';

const USAGE = 'usage: qjsm examples/piano-transcribe.js [options] FILE\n\noptions:\n  -o, --out FILE.mid  default the input with .mid\n  --json              also print the events as JSON on stdout\n  --models DIR        weights directory, default $ORT_WEIGHTS_DIR or models\n  --cpu               do not use CUDA even when ONNX Runtime has it\n  --threads N         ONNX Runtime threads';

function parse(args) {
  const o = { models: weightsDir(), cpu: false, json: false };

  for(let i = 0; i < args.length; i++) {
    const a = args[i];

    if(a == '-h' || a == '--help') return null;
    else if(a == '-o' || a == '--out') o.out = args[++i];
    else if(a == '--models') o.models = args[++i];
    else if(a == '--threads') o.threads = Number(args[++i]);
    else if(a == '--json') o.json = true;
    else if(a == '--cpu') o.cpu = true;
    else if(a.startsWith('-') || o.file) throw new Error(`unknown argument ${a}`);
    else o.file = a;
  }

  return o.file ? o : null;
}

function main(args) {
  const o = parse(args);
  let f;

  if(!o) {
    console.log(USAGE);

    return 1;
  }

  const model = requireModels('piano', ['note-pedal.onnx'], o.models)['note-pedal.onnx'];
  const cuda = !o.cpu && providers.includes('CUDAExecutionProvider');
  const session = { providers: cuda ? ['cuda'] : [], intraOpThreads: o.threads ?? 0, logLevel: 'error' };
  const out = o.out ?? o.file.replace(/\.[^./]*$/, '') + '.mid';
  const [audio] = decode(o.file, RATE, 1);

  const result = transcribe(audio, model, {
    session,
    progress: (done, total) => {
      std.err.puts(`\rsegment ${done}/${total}   `);
      std.err.flush();
    },
  });

  std.err.puts('\n');

  const bytes = midiFile(result);

  if(!(f = std.open(out, 'wb'))) throw new Error(`${out}: cannot write`);

  f.write(bytes.buffer, 0, bytes.length);
  f.close();

  if(o.json) console.log(JSON.stringify(result));

  std.err.puts(`wrote ${out}: ${result.notes.length} notes, ${result.pedals.length} pedal presses\n`);

  return 0;
}

try {
  std.exit(main(scriptArgs.slice(1)));
} catch(e) {
  std.err.puts(`piano-transcribe: ${e.message}\n`);
  std.exit(1);
}
