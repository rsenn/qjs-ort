/* weights.js: the model sets of the separation and transcription examples.
 * Quickjs only (os, std).
 *
 * Only the original PyTorch checkpoints are downloaded; the ONNX graphs are
 * converted here by tools/export-*.py, which need python with torch
 */
import * as os from 'os';
import * as std from 'std';
import { run } from './pcm.js';

const ZENODO = 'https://zenodo.org/records/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1';
const CHECKPOINT = 'piano_transcription_inference_data/note_F1=0.9677_pedal_F1=0.9186.pth';
const MD5 = '22b961b77c1878239fec963362097045';

/* name => directory below the weights directory, graphs and converter */
export const SETS = {
  separation: { dir: 'htdemucs_ft', files: ['drums.onnx', 'bass.onnx', 'other.onnx', 'vocals.onnx'], exporter: 'export-htdemucs.py' },
  piano: { dir: 'piano-transcription', files: ['note-pedal.onnx'], exporter: 'export-piano.py' },
};

const exists = p => os.stat(p)[1] === 0;
const tools = () => import.meta.url.replace(/^file:\/\//, '').replace(/[^/]*$/, '') + '../tools/';

/* weightsDir: $ORT_WEIGHTS_DIR, else models/ in the current directory */
export const weightsDir = () => std.getenv('ORT_WEIGHTS_DIR') || 'models';

/* modelFiles: the graphs of a set.
 *
 *   string  name  key of SETS
 *   string  dir   weights directory
 *
 *   returns  { <file>: path }
 */
export function modelFiles(name, dir = weightsDir()) {
  const set = SETS[name];

  return Object.fromEntries(set.files.map(f => [f, `${dir}/${set.dir}/${f}`]));
}

/* requireModels: modelFiles() of `files`, all present.
 *
 *   throws  Error naming the missing file and the command that makes it
 */
export function requireModels(name, files = SETS[name].files, dir = weightsDir()) {
  const all = modelFiles(name, dir);

  for(const f of files)
    if(!exists(all[f]))
      throw new Error(`${all[f]}: missing model, make it with '.weights ${name}' in qjsm lab/ort-shell.js, or python3 tools/${SETS[name].exporter}`);

  return all;
}

/* checkpoint: the piano transcriber's PyTorch file, fetched and verified */
function checkpoint() {
  const file = `${std.getenv('HOME')}/${CHECKPOINT}`;
  const part = `${file}.part`;

  if(!exists(file)) {
    os.mkdir(file.replace(/\/[^/]*$/, ''));
    run(['curl', '-L', '--fail', '-o', part, ZENODO]);
    verify(part);
    os.rename(part, file);
  }

  return file;
}

/* verify: the checkpoint is a pickle, never load an unknown one */
function verify(file) {
  const p = std.popen(`md5sum -- '${file.replace(/'/g, "'\\''")}'`, 'r');
  const sum = p.readAsString().slice(0, 32);

  p.close();

  if(sum != MD5) throw new Error(`${file}: md5 ${sum}, expected ${MD5}`);
}

/* fetchWeights: downloads a set's checkpoint and converts it to ONNX.
 * demucs downloads its own weights while converting.
 *
 *   string  name    key of SETS
 *   string  dir     weights directory
 *   string  python  interpreter with the exporter's packages, default $ORT_PYTHON
 *
 *   returns  the paths of the graphs
 */
export function fetchWeights(name, { dir = weightsDir(), python = std.getenv('ORT_PYTHON') || 'python3' } = {}) {
  const set = SETS[name];

  if(!set) throw new Error(`unknown set ${name}, one of ${Object.keys(SETS).join(', ')}`);

  const out = `${dir}/${set.dir}`;
  const args = name == 'piano' ? [checkpoint(), `${out}/${set.files[0]}`] : [out];

  run(['mkdir', '-p', out]);
  run([python, tools() + set.exporter, ...args]);

  return Object.values(modelFiles(name, dir));
}
