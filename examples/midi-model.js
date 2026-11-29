/*
 * midi-model.js - make music with skytnt/midi-model-tv2o-medium on ort.so and render it with fluidsynth.
 *
 * The model is a MIDI event transformer (two ONNX networks, see lab/midi-model.js). Give it instruments and it
 * writes a piece, or give it a .mid file and it continues it. The result is a .mid and a .wav.
 *
 * one time, 940 MB:   qjsm lab/ort-shell.js
 *                       ort> .download skytnt/midi-model-tv2o-medium onnx/model_token.onnx
 *                       ort> .download skytnt/midi-model-tv2o-medium onnx/model_base.onnx
 *                     (or:  .compose --fetch  in the shell)
 * from the project root:
 *   qjsm examples/midi-model.js --patch 0,33,48 --drums --events 300 --seed 3
 *   qjsm examples/midi-model.js --from out/demo/case1-jam.mid --events 200
 *
 * options (all optional):
 *   --patch A,B,..  General MIDI programs (0 piano, 33 fingered bass, 48 strings, 80 square lead) for channels 0, 1, ..
 *   --drums         add a drum kit on channel 9
 *   --from FILE     continue this .mid instead of starting from the instruments
 *   --bpm N         tempo, default 120
 *   --events N      new events to make, default 256 (about 4 per beat for a trio)
 *   --temp T --top-p P --top-k K --seed N   sampling, defaults 1, 0.98, 20, 0
 *   --out PATH      output without extension, default out/midi-model/example
 *   --model DIR     default models/skytnt--midi-model-tv2o-medium
 *   --soundfont F   .sf2 for fluidsynth, default $SOUNDFONT or the system GM font
 *   --no-render     only the .mid
 *   --threads N     ONNX Runtime threads
 *   --play          play the .wav when done (paplay, aplay or ffplay)
 */
import process from 'process';
import { compose, parseComposeArgs, play } from '../lab/midi-model.js';

let o;

try {
  o = { out: 'out/midi-model/example', ...parseComposeArgs(scriptArgs.slice(1)) };
} catch(e) {
  console.log(`${e.message}, see the top of this file`);
  process.exit(1);
}

const t0 = Date.now();

o.progress = (n, total) => {
  if(n % 25 == 0) process.stdout.write(`\r${n}/${total} events, ${((Date.now() - t0) / 1000).toFixed(0)} s   `);
};

const r = compose(o);

console.log(`\n${r.made} events after a prompt of ${r.prompt}, ${r.notes} notes, ${r.beats.toFixed(0)} beats, ${r.seconds.toFixed(1)} s to generate`);
console.log(`wrote ${r.mid}${r.wav ? ` and ${r.wav}` : ''}`);
if(o.play && r.wav) play(r.wav);

process.exit(0);
