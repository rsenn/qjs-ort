// synth-params-ort-test.js - the ONNX export of the inverse synth model on ort.so against PyTorch and the pure-JS model
//   QUICKJS_MODULE_PATH=build/x86_64-linux-debug qjsm tests/synth-params-ort-test.js out/synth-params.nnw
//   (reads <model>.onnx, <model>.meta.json and <model>.nnw.check.nnw, which train/synth-params.py and
//   train/onnx_export.py write)
import * as std from 'std';
import { SynthParams } from '../nn/models/synth-params.js';
import { SynthParamsOrt } from '../nn/models/synth-params-ort.js';
import { loadWeights } from '../nn/nn.js';

function readBuf(path) {
  const f = std.open(path, 'rb');

  if(!f) throw new Error(`cannot open ${path}`);

  f.seek(0, std.SEEK_END);

  const n = f.tell();
  const b = new ArrayBuffer(n);

  f.seek(0, std.SEEK_SET);
  f.read(b, 0, n);
  f.close();

  return b;
}

const path = scriptArgs[1];

if(!path) {
  console.log('usage: synth-params-ort-test.js <model.nnw>');
  std.exit(1);
}

const base = path.replace(/\.nnw$/, '');
const meta = JSON.parse(std.loadFile(base + '.meta.json'));
const js = SynthParams.load(readBuf(path));
const ort = await SynthParamsOrt.load(readBuf(base + '.onnx'), meta);
const check = loadWeights(readBuf(path + '.check.nnw'));
const { features, midi, out } = check.tensors;
const per = features.shape[1] * features.shape[2], nOut = out.shape[1];
let vsTorch = 0, vsJs = 0, sameLabels = 0;
let ortMs = 0;

for(let i = 0; i < features.shape[0]; i++) {
  const mel = features.data.subarray(i * per, (i + 1) * per);
  const t0 = Date.now();
  const got = await ort.forward(mel, midi.data[i]);

  ortMs += Date.now() - t0;
  const ref = js.forward(mel, midi.data[i]);

  for(let k = 0; k < nOut; k++) {
    vsTorch = Math.max(vsTorch, Math.abs(got[k] - out.data[i * nOut + k]));
    vsJs = Math.max(vsJs, Math.abs(got[k] - ref[k]));
  }

  const a = await ort.predict(mel, midi.data[i]), b = js.predict(mel, midi.data[i]);

  if(a.every((v, k) => Math.abs(v - b[k]) < 1e-3 || meta.spec.params[k].type == 'choice' && v === b[k])) sameLabels++;
}

console.log(`${features.shape[0]} inputs: max diff to PyTorch ${vsTorch.toExponential(2)}, to the pure-JS model ${vsJs.toExponential(2)}, ${(ortMs / features.shape[0]).toFixed(1)} ms per note on ort, ${sameLabels} same labels`);

let fails = 0;
const ok = (name, cond) => {
  if(!cond) fails++;
  console.log(`${cond ? 'ok  ' : 'FAIL'} ${name}`);
};

ok('ort output equals PyTorch', vsTorch < 1e-3);
ok('ort output equals the pure-JS model', vsJs < 1e-3);
ok('decoded labels agree', sameLabels == features.shape[0]);

ort.release();

if(fails) throw new Error(`${fails} failed`);
console.log('ok');
