/*
 * examples/coderank-query.js - query an existing .coderank-index.json
 *
 * Usage:
 *   qjsm examples/coderank-query.js <index.json> <function-file.js> <functionName> [--top N]
 *   qjsm examples/coderank-query.js <index.json> --text "function card text" [--top N]
 */
import fs from 'fs';
import path from 'path';
import process from 'process';
import { Session, Tensor } from 'ort';

const argv = scriptArgs.slice(1);
let indexPath, fnFile, fnName, rawText, textFile, TOP = 10;

for (let i = 0; i < argv.length; i++) {
  const a = argv[i];
  if (a === '--top') TOP = +argv[++i] || 10;
  else if (a === '--text') rawText = argv[++i];
    else if (a === '--text-file') textFile = argv[++i];
  else if (a === '--text-file=') textFile = a.slice(12);
  else if (a.startsWith('--text-file=')) textFile = a.slice(12);
  else if (!indexPath) indexPath = argv[i];
  else if (!fnFile) fnFile = argv[i];
  else if (!fnName) fnName = argv[i];
}

if (textFile) rawText = fs.readFileSync(textFile, 'utf8');

if (!indexPath || (!rawText && (!fnFile || !fnName))) {
  process.stderr.write('usage: qjsm examples/coderank-query.js <index.json> (<file.js> <fnName> | --text TEXT) [--top N]\n');
  process.exit(2);
}

const MODEL_DIR = path.resolve('models/sirasagi62--code-rank-embed-onnx');
const index = JSON.parse(fs.readFileSync(indexPath, 'utf8'));

/* --- model + WordPiece tokenizer (same as coderank.js) --- */
const session = new Session(path.join(MODEL_DIR, 'model.onnx'));
const tokJson = JSON.parse(fs.readFileSync(path.join(MODEL_DIR, 'tokenizer.json'), 'utf8'));
const vocab = tokJson.model.vocab;
const unkId = vocab['[UNK]'] ?? 100;
const clsId = vocab['[CLS]'] ?? 101;
const sepId = vocab['[SEP]'] ?? 102;
const DO_LOWER = !!(tokJson.normalizer && tokJson.normalizer.lowercase);
const MAX_INPUT_CHARS = tokJson.truncation?.max_length || 512;

function isPunct(ch) {
  const c = ch.charCodeAt(0);
  return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) ||
         (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
}

function basicTokenize(text) {
  const out = [];
  let cur = '';
  const flush = () => { if (cur) { out.push(cur); cur = ''; } };
  for (const ch of text) {
    const c = ch.charCodeAt(0);
    if (c === 0 || c === 0xFFFD || (c < 0x20 && ch !== '\t' && ch !== '\n' && ch !== '\r')) continue;
    if (ch === '\t' || ch === '\n' || ch === '\r' || /\s/.test(ch)) flush();
    else if (isPunct(ch)) { flush(); out.push(ch); }
    else cur += ch;
  }
  flush();
  return out;
}

function wordpiece(word) {
  if (DO_LOWER) word = word.toLowerCase();
  const ids = [];
  let start = 0;
  const n = word.length;
  while (start < n) {
    let end = n;
    let foundId = -1;
    while (start < end) {
      let sub = word.slice(start, end);
      if (start > 0) sub = '##' + sub;
      const id = vocab[sub];
      if (id !== undefined) { foundId = id; break; }
      end--;
    }
    if (foundId === -1) { ids.push(unkId); break; }
    ids.push(foundId);
    start = end;
  }
  return ids;
}

function tokenize(text, maxLen = MAX_INPUT_CHARS) {
  const rawIds = [];
  for (const p of basicTokenize(text.replace(/\r\n?/g, '\n'))) {
    for (const id of wordpiece(p)) rawIds.push(Number.isFinite(id) ? id : unkId);
  }
  const kept = rawIds.length > maxLen - 2 ? rawIds.slice(0, maxLen - 2) : rawIds;
  const ids = [clsId, ...kept, sepId];
  return {
    inputIds: new BigInt64Array(ids.map(x => BigInt(x))),
    attentionMask: new BigInt64Array(ids.map(() => 1n)),
  };
}

function encode(text) {
  const { inputIds, attentionMask } = tokenize(text);
  const out = session.run({
    input_ids: new Tensor('int64', inputIds, [1, inputIds.length]),
    attention_mask: new Tensor('int64', attentionMask, [1, inputIds.length]),
  }, ['sentence_embedding']);
  return out['sentence_embedding'].data.slice();
}

function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

/* --- build the function card --- */
function extractFunctionCard(file, name) {
  const src = fs.readFileSync(file, 'utf8');

  /* simple brace matcher from `function <name>(` or `const <name> = (` / `<name> = (` */
  const re = new RegExp(`(?:function\\s+${name}\\s*\\(|(?:const|let|var)\\s+${name}\\s*=\\s*(?:async\\s*)?(?:function|\\())`, 'm');
  const m = re.exec(src);
  if (!m) throw new Error(`function ${name} not found in ${file}`);

  let i = src.indexOf('{', m.index);
  if (i < 0) throw new Error(`no body brace for ${name}`);

  let depth = 0, end = -1;
  for (let j = i; j < src.length; j++) {
    if (src[j] === '{') depth++;
    else if (src[j] === '}') { depth--; if (depth === 0) { end = j + 1; break; } }
  }
  if (end < 0) throw new Error(`unmatched braces for ${name}`);

  const body = src.slice(m.index, end);
  const header = `Function: ${name}\nFile: ${path.basename(file)}\n`;
  return header + body.slice(0, 1800);
}

const card = rawText ?? extractFunctionCard(fnFile, fnName);

/* --- embed and rank --- */
const vec = encode(card);
const all = [
  ...index.files.map(e => ({ kind: 'file', path: e.path, sim: cosine(vec, Float32Array.from(e.vec)) })),
  ...index.dirs.map(e => ({ kind: 'dir', path: e.path, sim: cosine(vec, Float32Array.from(e.vec)) })),
].sort((a, b) => b.sim - a.sim);

console.log(`Query card (${card.length} chars):\n${card.slice(0, 200)}${card.length > 200 ? '\n…' : ''}\n`);
console.log(`Top ${TOP} candidate destinations:`);
for (const r of all.slice(0, TOP)) {
  console.log(`  ${r.sim.toFixed(4)}  [${r.kind}]  ${r.path}`);
}
