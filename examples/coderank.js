/*
 * examples/coderank.js - index a source tree with CodeRankEmbed.
 *
 * Usage:
 *   qjsm examples/coderank.js [ROOT] [options]
 */
import fs from "fs";
import path from "path";
import process from "process";
import { Session, Tensor } from "ort";

const USAGE = `usage: qjsm examples/coderank.js [ROOT] [options]

Index every directory (including ROOT itself) and source file under ROOT with
CodeRankEmbed, rank them against a query, and write <ROOT>/.coderank-index.json.

arguments:
  ROOT                 directory to index, default "."

options:
  -q, --query TEXT     query text to rank against
                       (default: "Represent this query for searching relevant code: parse JSON config")
  --max-files N        maximum number of source files to embed, default 2000
  --model DIR          CodeRankEmbed model directory
                       (default: models/sirasagi62--code-rank-embed-onnx)
  -v, --verbose        log every step to stderr (model load, tokenizer, walk,
                       each encode, ranking, file write)
  -h, --help           print this help and exit

output:
  stdout               top 20 ranked directories and files with cosine similarity
  stderr               progress and diagnostics (only with --verbose, plus errors)
  <ROOT>/.coderank-index.json   query vector, directory vectors, file vectors
`;

/* ---------------- args ---------------- */
const argv = scriptArgs.slice(1);
let ROOT = ".";
let QUERY = "Represent this query for searching relevant code: parse JSON config";
let MAX_FILES = 2000;
let MODEL_DIR = "models/sirasagi62--code-rank-embed-onnx";
let VERBOSE = false;

for(let i = 0; i < argv.length; i++) {
  const a = argv[i];

  if(a === "-h" || a === "--help") {
    process.stdout.write(USAGE);
    process.exit(0);
  } else if(a === "-v" || a === "--verbose") {
    VERBOSE = true;
  } else if(a === "-q" || a === "--query") {
    if(i + 1 >= argv.length) {
      process.stderr.write(`${a}: missing argument\n`);
      process.exit(2);
    }
    QUERY = argv[++i];
  } else if(a === "--max-files") {
    if(i + 1 >= argv.length || !/^\d+$/.test(argv[i + 1])) {
      process.stderr.write(`--max-files: expected a non-negative integer\n`);
      process.exit(2);
    }
    MAX_FILES = +argv[++i];
  } else if(a === "--model") {
    if(i + 1 >= argv.length) {
      process.stderr.write(`--model: missing argument\n`);
      process.exit(2);
    }
    MODEL_DIR = argv[++i];
  } else if(a.startsWith("-")) {
    process.stderr.write(`unknown option: ${a}\n`);
    process.stderr.write(`try: qjsm examples/coderank.js --help\n`);
    process.exit(2);
  } else {
    ROOT = a;
  }
}

ROOT = path.resolve(ROOT);
MODEL_DIR = path.resolve(MODEL_DIR);

const log = (...args) => {
  if(VERBOSE) process.stderr.write(`[coderank] ${args.join(" ")}\n`);
};

log(`root=${ROOT}`);
log(`model=${MODEL_DIR}`);
log(`query=${JSON.stringify(QUERY)}`);
log(`max-files=${MAX_FILES}`);

/* ---------------- model ---------------- */
const modelPath = path.join(MODEL_DIR, "model.onnx");
log(`loading model ${modelPath}`);
const session = new Session(modelPath);
log(`loaded; inputs=[${session.inputNames.join(", ")}] outputs=[${session.outputNames.join(", ")}]`);

/* ---------------- tokenizer (WordPiece from tokenizer.json) ---------------- */
const tokPath = path.join(MODEL_DIR, "tokenizer.json");
log(`loading tokenizer ${tokPath}`);
const tokJson = JSON.parse(fs.readFileSync(tokPath, "utf8"));
const vocab = tokJson.model.vocab;
const unkId = vocab["[UNK]"] ?? 100;
const clsId = vocab["[CLS]"] ?? 101;
const sepId = vocab["[SEP]"] ?? 102;
const padId = vocab["[PAD]"] ?? 0;
const DO_LOWER = !!(tokJson.normalizer && tokJson.normalizer.lowercase);
const MAX_INPUT_CHARS = tokJson.truncation?.max_length || 512;

log(`vocab=${Object.keys(vocab).length} cls=${clsId} sep=${sepId} unk=${unkId} pad=${padId} lower=${DO_LOWER}`);

function isPunct(ch) {
  const c = ch.charCodeAt(0);
  return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126);
}

/* BERT BasicTokenizer: clean control chars, split on whitespace, isolate ASCII punctuation */
function basicTokenize(text) {
  const out = [];
  let cur = "";
  const flush = () => {
    if(cur) {
      out.push(cur);
      cur = "";
    }
  };

  for(const ch of text) {
    const c = ch.charCodeAt(0);

    if(c === 0 || c === 0xfffd || (c < 0x20 && ch !== "\t" && ch !== "\n" && ch !== "\r")) {
      continue;
    }
    if(ch === "\t" || ch === "\n" || ch === "\r" || /\s/.test(ch)) {
      flush();
    } else if(isPunct(ch)) {
      flush();
      out.push(ch);
    } else {
      cur += ch;
    }
  }
  flush();
  return out;
}

/* WordPiece: greedy longest-match from start; remainder prefixed with "##" */
function wordpiece(word) {
  if(DO_LOWER) word = word.toLowerCase();

  const ids = [];
  let start = 0;
  const n = word.length;

  while(start < n) {
    let end = n;
    let foundId = -1;

    while(start < end) {
      let sub = word.slice(start, end);
      if(start > 0) sub = "##" + sub;
      const id = vocab[sub];

      if(id !== undefined) {
        foundId = id;
        break;
      }
      end--;
    }

    if(foundId === -1) {
      ids.push(unkId);
      break;
    }

    ids.push(foundId);
    start = end;
  }

  return ids;
}

function tokenize(text, maxLen = MAX_INPUT_CHARS) {
  const clean = text.replace(/\r\n?/g, '\n');
  const pieces = basicTokenize(clean);

  const rawIds = [];
  for (const p of pieces) {
    const wp = wordpiece(p);
    for (const id of wp) rawIds.push(Number.isFinite(id) ? id : unkId);
  }

  const truncated = rawIds.length > maxLen - 2;
  const kept = truncated ? rawIds.slice(0, maxLen - 2) : rawIds;
  const ids = [clsId, ...kept, sepId];

  return {
    inputIds: new BigInt64Array(ids.map(x => BigInt(x))),
    attentionMask: new BigInt64Array(ids.map(() => 1n)),
    meta: { rawCount: rawIds.length, truncated, pieces: pieces.length },
  };
}

/* reverse vocab for verbose logging */
let idToToken = null;
function tokenOf(id) {
  if(!idToToken) {
    idToToken = new Map();
    for(const [tok, i] of Object.entries(vocab)) idToToken.set(i, tok);
  }
  return idToToken.get(id) ?? `<${id}>`;
}

function previewTokens(ids, max = 16) {
  const toks = ids.slice(0, max).map(tokenOf);
  const more = ids.length > max ? ` … (+${ids.length - max})` : "";
  return toks.join(" ") + more;
}

function encode(text, label) {
  const { inputIds, attentionMask, meta } = tokenize(text);

  if(VERBOSE) {
    const ids = Array.from(inputIds, x => Number(x));
    const inner = ids.slice(1, -1);
    const unkPos = [];
    for(let i = 0; i < inner.length; i++) if(inner[i] === unkId) unkPos.push(i);

    const kind = label.startsWith("dir:") ? "DIR " : label.startsWith("file:") ? "FILE" : "QRY ";
    const name = label.replace(/^(dir|file|query):?/, "") || label;

    log(`[${kind}] ${name}`);
    log(`       chars=${text.length}  tokens=${inner.length}/${meta.rawCount}` + (meta.truncated ? "  (truncated)" : "") + `  unk=${unkPos.length}`);
    log(`       tokens: ${previewTokens(ids)}`);
    if(unkPos.length) log(`       UNKs at positions: ${unkPos.slice(0, 12).join(",")}`);
  }

  const t0 = Date.now();
  const out = session.run(
    {
      input_ids: new Tensor("int64", inputIds, [1, inputIds.length]),
      attention_mask: new Tensor("int64", attentionMask, [1, inputIds.length]),
    },
    ["sentence_embedding"],
  );
  const data = out["sentence_embedding"].data.slice();
  if(VERBOSE) log(`       embedded in ${Date.now() - t0}ms`);
  return data;
}

function cosine(a, b) {
  let dot = 0,
    na = 0,
    nb = 0;
  for(let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb));
}

/* ---------------- tree walk ---------------- */
const SKIP_DIRS = new Set([".git", "node_modules", "models", "out", "build", "third_party", "__pycache__", ".migration-state"]);
const SOURCE_EXT = new Set([".c", ".h", ".cc", ".cpp", ".hpp", ".js", ".mjs", ".cjs", ".ts", ".jsx", ".tsx", ".py", ".sh", ".cmake", ".txt", ".md", ".json", ".yml", ".yaml", ".html", ".css"]);
const EXTRA_NAMES = new Set(["CMakeLists.txt", "Makefile", "README.md", "LICENSE", "CLAUDE.md", "PROMPTS.md", "TODO.md"]);

function isSourceFile(name) {
  if(EXTRA_NAMES.has(name)) return true;
  return SOURCE_EXT.has(path.extname(name).toLowerCase());
}

function walk(dir, rel, dirs, files) {
  let entries;
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch(e) {
    log(`walk: cannot read ${dir}: ${e.message}`);
    return;
  }

  const fileNames = [],
    subNames = [];
  for(const e of entries) {
    if(e.name.startsWith(".") && e.name !== ".clang-format") continue;
    if(e.isDirectory()) {
      if(SKIP_DIRS.has(e.name)) {
        log(`walk: skip dir ${rel ? `${rel}/` : ""}${e.name}`);
        continue;
      }
      subNames.push(e.name + "/");
      const subRel = rel ? `${rel}/${e.name}` : e.name;
      log(`walk: enter dir ${subRel}`);
      walk(path.join(dir, e.name), subRel, dirs, files);
    } else if(e.isFile()) {
      fileNames.push(e.name);
      if(isSourceFile(e.name) && files.length < MAX_FILES) {
        const fileRel = rel ? `${rel}/${e.name}` : e.name;
        files.push({ path: fileRel, dir, name: e.name });
      } else if(isSourceFile(e.name)) {
        log(`walk: max-files reached, skip ${rel ? `${rel}/` : ""}${e.name}`);
      }
    }
  }
  dirs.push({ path: rel || ".", dir, fileNames, subNames });
  log(`walk: done dir ${rel || "."} (${fileNames.length} files, ${subNames.length} subdirs)`);
}

/* ---------------- index ---------------- */
log(`walking ${ROOT}`);
const dirs = [],
  files = [];
walk(ROOT, "", dirs, files);
log(`walk complete: ${dirs.length} dirs, ${files.length} source files`);

const dirVecs = [];
for(const d of dirs) {
  const text = [`Directory: ${d.path}`, d.fileNames?.length ? `Files: ${d.fileNames.join(", ")}` : "", d.subNames?.length ? `Subdirs: ${d.subNames.join(", ")}` : ""].filter(Boolean).join("\n");

  const t0 = Date.now();
  const vec = encode(text, `dir:${d.path}`);
  dirVecs.push({ path: d.path, vec });
  log(`[dir] ${d.path} ${Date.now() - t0}ms`);
}

const fileVecs = [];
for(let idx = 0; idx < files.length; idx++) {
  const f = files[idx];
  let content = "";
  try {
    content = fs.readFileSync(path.join(f.dir, f.name), "utf8");
  } catch(e) {
    log(`read failed ${f.path}: ${e.message}`);
  }
  content = content.replace(/\r\n?/g, "\n");

  const text = `File: ${f.path}\n${content.slice(0, 2000)}`;
  const t0 = Date.now();
  const vec = encode(text, `file:${f.path}`);
  fileVecs.push({ path: f.path, vec });
  log(`[file] ${idx + 1}/${files.length} ${f.path} ${Date.now() - t0}ms`);
}

const tQuery = Date.now();
const queryVec = encode(QUERY, "query");
log(`query encoded in ${Date.now() - tQuery}ms`);

const ranked = [
  ...dirVecs.map(e => ({ kind: "dir", path: e.path, sim: cosine(queryVec, e.vec), vec: e.vec })),
  ...fileVecs.map(e => ({ kind: "file", path: e.path, sim: cosine(queryVec, e.vec), vec: e.vec })),
].sort((a, b) => b.sim - a.sim);

console.log(`Top 20 matches for query: ${QUERY}`);
for(const r of ranked.slice(0, 20)) {
  console.log(`  ${r.sim.toFixed(4)}  [${r.kind}]  ${r.path}`);
}

const index = {
  root: ROOT,
  query: QUERY,
  dims: queryVec.length,
  queryVec: Array.from(queryVec),
  dirs: dirVecs.map(e => ({ path: e.path, vec: Array.from(e.vec) })),
  files: fileVecs.map(e => ({ path: e.path, vec: Array.from(e.vec) })),
};
const outPath = path.join(ROOT, ".coderank-index.json");
log(`writing ${outPath}`);
fs.writeFileSync(outPath, JSON.stringify(index));
log(`wrote ${outPath} (${(fs.statSync(outPath).size / 1048576).toFixed(2)} MB)`);
