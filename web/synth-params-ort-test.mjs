// the inverse synth model on onnxruntime-web, through the shim, in node:
//   node --import ./web/register-ort.mjs web/synth-params-ort-test.mjs out/synth-params.nnw
// the same SynthParamsOrt code as on ort.so (tests/synth-params-ort-test.js)
import { readFileSync } from 'node:fs';
import { SynthParamsOrt } from '../nn/models/synth-params-ort.js';
import { SynthParams } from '../nn/models/synth-params.js';
import { loadWeights } from '../nn/nn.js';

const path = process.argv[2];

if(!path) {
  console.log('usage: synth-params-ort-test.mjs <model.nnw>');
  process.exit(1);
}

const base = path.replace(/\.nnw$/, '');
const buf = f => { const b = readFileSync(f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const meta = JSON.parse(readFileSync(base + '.meta.json', 'utf8'));
const web = await SynthParamsOrt.load(new Uint8Array(buf(base + '.onnx')), meta);
const js = SynthParams.load(buf(path));
const check = loadWeights(buf(path + '.check.nnw'));
const { features, midi, out } = check.tensors;
const per = features.shape[1] * features.shape[2], nOut = out.shape[1];
let vsTorch = 0, vsJs = 0;

for(let i = 0; i < features.shape[0]; i++) {
  const mel = features.data.subarray(i * per, (i + 1) * per);
  const got = await web.forward(mel, midi.data[i]);
  const ref = js.forward(mel, midi.data[i]);

  for(let k = 0; k < nOut; k++) {
    vsTorch = Math.max(vsTorch, Math.abs(got[k] - out.data[i * nOut + k]));
    vsJs = Math.max(vsJs, Math.abs(got[k] - ref[k]));
  }
}

console.log(`${features.shape[0]} inputs: max diff to PyTorch ${vsTorch.toExponential(2)}, to the pure-JS model ${vsJs.toExponential(2)}`);

if(!(vsTorch < 1e-3 && vsJs < 1e-3)) throw new Error('onnxruntime-web output differs');
console.log('ok');
await web.release();
