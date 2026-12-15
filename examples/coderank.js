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
  --no-internal        index only exported functions and classes, not the
                       top-level non-exported ones (smaller index)
  --model DIR          CodeRankEmbed model directory
                       (default: models/sirasagi62--code-rank-embed-onnx)
  -v, --verbose        log every step to stderr (model load, tokenizer, walk,
                       each encode, ranking, file write)
  -h, --help           print this help and exit

output:
  stdout               top 20 ranked directories and files with cosine similarity
  stderr               progress and diagnostics (only with --verbose, plus errors)
  <ROOT>/.coderank-index.json   version 2: query vector, directory vectors, file
                       vectors (built from a file card: path, banner, exports,
                       imports) and one vector per function/class ("exports")
`;

/* ---------------- args ---------------- */
const argv = scriptArgs.slice(1);
let ROOT = ".";
let QUERY = "Represent this query for searching relevant code: parse JSON config";
let MAX_FILES = 2000;
let MODEL_DIR = "models/sirasagi62--code-rank-embed-onnx";
let VERBOSE = false;
let INTERNAL = true;

for(let i = 0; i < argv.length; i++) {
  const a = argv[i];

  if(a === "-h" || a === "--help") {
    process.stdout.write(USAGE);
    process.exit(0);
  } else if(a === "-v" || a === "--verbose") {
    VERBOSE = true;
  } else if(a === "--no-internal") {
    INTERNAL = false;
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

    const kind = label.startsWith("dir:") ? "DIR " : label.startsWith("file:") ? "FILE" : label.startsWith("export:") ? "EXP " : "QRY ";
    const name = label.replace(/^(dir|file|export|query):?/, "") || label;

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

/* ---------------- JS declaration scanner ---------------- */
const JS_EXT = new Set([".js", ".mjs", ".cjs"]);
const EXPORT_CHARS = 2500;

/* shorten a vector to 6 significant digits, keeps the index small */
function pack(vec) {
  return Array.from(vec, x => Number(x.toPrecision(6)));
}

/* previous non-blank character before position i, or "" */
function prevSig(src, i) {
  while(--i >= 0) if(!/\s/.test(src[i])) return src[i];
  return "";
}

/* end of the template literal whose opening backtick is at i */
function skipTemplate(src, i) {
  for(i++; i < src.length; i++) {
    if(src[i] === "\\") i++;
    else if(src[i] === "`") return i + 1;
    else if(src[i] === "$" && src[i + 1] === "{") i = skipBalanced(src, i + 1) - 1;
  }
  return src.length;
}

/* index after a comment, string, template or regex literal starting at i, else i */
function skipSpecial(src, i) {
  const c = src[i];

  if(c === "/" && src[i + 1] === "/") {
    const e = src.indexOf("\n", i);
    return e < 0 ? src.length : e;
  }
  if(c === "/" && src[i + 1] === "*") {
    const e = src.indexOf("*/", i + 2);
    return e < 0 ? src.length : e + 2;
  }
  if(c === '"' || c === "'") {
    for(i++; i < src.length && src[i] !== c && src[i] !== "\n"; i++) if(src[i] === "\\") i++;
    return i + 1;
  }
  if(c === "`") return skipTemplate(src, i);
  if(c === "/" && /^[(,=:[!&|?{};+\-*%<>~^]?$/.test(prevSig(src, i))) {
    let cls = false;

    for(i++; i < src.length && src[i] !== "\n"; i++) {
      if(src[i] === "\\") i++;
      else if(src[i] === "[") cls = true;
      else if(src[i] === "]") cls = false;
      else if(src[i] === "/" && !cls) return i + 1;
    }
    return i;
  }
  return i;
}

/* index after the bracket group opened at i, brackets inside literals ignored */
function skipBalanced(src, i) {
  let depth = 0;

  while(i < src.length) {
    const j = skipSpecial(src, i);

    if(j !== i) {
      i = j;
      continue;
    }
    if("([{".includes(src[i])) depth++;
    else if(")]}".includes(src[i]) && --depth <= 0) return i + 1;
    i++;
  }
  return src.length;
}

/* index of the first char in `chars` at bracket depth 0 from i, literals skipped */
function findTop(src, i, chars) {
  while(i < src.length) {
    const j = skipSpecial(src, i);

    if(j !== i) {
      i = j;
      continue;
    }
    if(chars.includes(src[i])) return i;
    if("([{".includes(src[i])) {
      i = skipBalanced(src, i);
      continue;
    }
    i++;
  }
  return src.length;
}

/* end of the statement starting at i: ';' at depth 0, or a line break not continued */
function statementEnd(src, i) {
  while(i < src.length) {
    const e = findTop(src, i, ";\n");

    if(src[e] !== "\n") return Math.min(e + 1, src.length);

    const rest = /^\s*(.?)/.exec(src.slice(e, e + 200))[1];
    const last = prevSig(src, e);

    if(!/[.?:+\-*\/|&,=>(\[]/.test(rest) && !/[,=>(\[+\-*\/|&?:]/.test(last)) return e;
    i = e + 1;
  }
  return src.length;
}

/* the comment block directly above src[start], raw text, or "" */
function leadingComment(src, start) {
  const lines = src.slice(0, start).split("\n");
  let n = lines.length - 1; /* the line holding `start` */
  let t = n > 0 ? lines[n - 1].trim() : "";

  if(!t) return "";
  if(t.endsWith("*/")) {
    let k = n - 1;

    while(k >= 0 && !lines[k].includes("/*")) k--;
    return k < 0 ? "" : lines.slice(k, n).join("\n").trim();
  }
  if(t.startsWith("//")) {
    let k = n - 1;

    while(k > 0 && lines[k - 1].trim().startsWith("//")) k--;
    return lines.slice(k, n).join("\n").trim();
  }
  return "";
}

/* comment text without markers, one line per line */
function cleanComment(c) {
  return c
    .split("\n")
    .map(l => l.replace(/^\s*(\/\*+|\*\/|\*+|\/\/+)\s?/, "").replace(/\s*\*\/\s*$/, "").trim())
    .filter(Boolean);
}

/* top-level function, class and function-valued const declarations of a JS source */
function scanDecls(src) {
  const decls = [];
  const reexport = new Map(); /* local name -> exported name */
  const RE_FN = /(export\s+)?(default\s+)?(async\s+)?function\s*\*?\s*([\w$]+)/y;
  const RE_CLS = /(export\s+)?(default\s+)?class\s+([\w$]+)/y;
  const RE_VAR = /(export\s+)?(?:const|let|var)\s+([\w$]+)\s*=\s*/y;
  const RE_LIST = /export\s*\{([^}]*)\}(\s*from\b)?/y;
  let i = 0;

  while(i < src.length) {
    const j = skipSpecial(src, i);

    if(j !== i) {
      i = j;
      continue;
    }

    const c = src[i];

    if("([{".includes(c)) {
      i = skipBalanced(src, i);
      continue;
    }
    if(!(i === 0 || src[i - 1] === "\n") || /\s/.test(c)) {
      i++;
      continue;
    }

    let m,
      d = null;

    RE_FN.lastIndex = i;
    RE_CLS.lastIndex = i;
    RE_VAR.lastIndex = i;
    RE_LIST.lastIndex = i;

    if((m = RE_FN.exec(src))) {
      const params = findTop(src, m.index + m[0].length, "(");

      d = { name: m[4], exported: !!m[1], start: i, end: skipBalanced(src, findTop(src, skipBalanced(src, params), "{")) };
    } else if((m = RE_CLS.exec(src))) {
      d = { name: m[3], exported: !!m[1], start: i, end: skipBalanced(src, findTop(src, m.index + m[0].length, "{")) };
    } else if((m = RE_VAR.exec(src))) {
      const at = m.index + m[0].length;
      const fm = /^(async\s+)?(function\b|[\w$]+\s*=>|\()/.exec(src.slice(at, at + 40));
      let ok = !!fm;

      if(fm && fm[2] === "(") {
        const close = skipBalanced(src, at + (fm[1] ? fm[1].length : 0));
        ok = /^\s*=>/.test(src.slice(close, close + 20));
      }
      if(ok) d = { name: m[2], exported: !!m[1], start: i, end: statementEnd(src, at) };
    } else if((m = RE_LIST.exec(src))) {
      if(!m[2]) {
        for(const part of m[1].split(",")) {
          const p = part.trim().split(/\s+as\s+/);

          if(p[0]) reexport.set(p[0], p[1] || p[0]);
        }
      }
      i = m.index + m[0].length;
      continue;
    }

    if(d) {
      d.comment = leadingComment(src, d.start);
      d.code = src.slice(d.start, d.end);
      decls.push(d);
      i = Math.max(d.end, i + 1);
    } else {
      i++;
    }
  }

  for(const d of decls) {
    if(reexport.has(d.name)) {
      d.exported = true;
      d.name = reexport.get(d.name);
    }
    d.internal = !d.exported;
  }
  return decls;
}

/* text embedded for one declaration: comment, signature and body */
function declText(d) {
  return ((d.comment ? d.comment + "\n" : "") + d.code).slice(0, EXPORT_CHARS);
}

/* file banner: the comment block at the top of the file as one line */
function fileBanner(src) {
  const s = src.replace(/^#![^\n]*\n/, "").replace(/^\s+/, "");
  let c = "";
  let m;

  if(s.startsWith("/*")) {
    const e = s.indexOf("*/");

    c = e < 0 ? s : s.slice(0, e + 2);
  } else if((m = /^(?:\/\/[^\n]*(?:\n|$))+/.exec(s))) {
    c = m[0];
  }
  return cleanComment(c).join(" ").slice(0, 400);
}

/* module specifiers imported or re-exported by the source */
function fileImports(src) {
  const RE = /\b(?:import|export)\b[^'";]*?\bfrom\s*['"]([^'"]+)['"]|\bimport\s*['"]([^'"]+)['"]|\brequire\(\s*['"]([^'"]+)['"]\s*\)/g;
  const set = new Set();
  let m;

  while((m = RE.exec(src))) set.add(m[1] || m[2] || m[3]);
  return [...set];
}

/* the text a source file is indexed by: path and names first, truncation drops the tail */
function fileCard(relPath, src, decls) {
  const lines = [`path: ${relPath}`];
  const banner = fileBanner(src);
  const ex = decls
    .filter(d => !d.internal)
    .map(d => {
      const first = cleanComment(d.comment)[0];

      return first ? `${d.name} - ${first.slice(0, 80)}` : d.name;
    });
  const imps = fileImports(src);

  if(banner) lines.push(banner);
  if(ex.length) lines.push(`exports: ${ex.join("; ").slice(0, 700)}`);
  if(imps.length) lines.push(`imports: ${imps.join(", ")}`);
  return lines.join("\n");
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

const fileVecs = [],
  exportVecs = [];
for(let idx = 0; idx < files.length; idx++) {
  const f = files[idx];
  let content = "";
  try {
    content = fs.readFileSync(path.join(f.dir, f.name), "utf8");
  } catch(e) {
    log(`read failed ${f.path}: ${e.message}`);
  }
  content = content.replace(/\r\n?/g, "\n");

  let decls = [];
  let text;

  if(JS_EXT.has(path.extname(f.name).toLowerCase())) {
    try {
      decls = scanDecls(content);
    } catch(e) {
      log(`scan failed ${f.path}: ${e.message}`);
    }
    text = fileCard(f.path, content, decls);
  } else {
    text = `path: ${f.path}\n${content.slice(0, 1200)}`;
  }

  const t0 = Date.now();
  const vec = encode(text, `file:${f.path}`);
  fileVecs.push({ path: f.path, vec });
  log(`[file] ${idx + 1}/${files.length} ${f.path} ${Date.now() - t0}ms`);

  for(const d of decls) {
    if(d.internal && !INTERNAL) continue;

    const t1 = Date.now();
    const evec = encode(declText(d), `export:${f.path}#${d.name}`);
    exportVecs.push({ path: f.path, name: d.name, internal: d.internal, vec: evec });
    log(`[export] ${f.path}#${d.name}${d.internal ? " (internal)" : ""} ${Date.now() - t1}ms`);
  }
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
  version: 2,
  root: ROOT,
  query: QUERY,
  dims: queryVec.length,
  queryVec: Array.from(queryVec),
  dirs: dirVecs.map(e => ({ path: e.path, vec: Array.from(e.vec) })),
  files: fileVecs.map(e => ({ path: e.path, vec: Array.from(e.vec) })),
  exports: exportVecs.map(e => {
    const o = { path: e.path, name: e.name };
    if(e.internal) o.internal = true;
    o.vec = pack(e.vec);
    return o;
  }),
};
const outPath = path.join(ROOT, ".coderank-index.json");
log(`writing ${outPath}`);
fs.writeFileSync(outPath, JSON.stringify(index));
log(`wrote ${outPath} (${(fs.statSync(outPath).size / 1048576).toFixed(2)} MB)`);
