/*
 * ort-shell.js - search, describe and download models on the Hugging Face Hub, and a shell around them.
 *
 * Plain functions that return data and print nothing, so a script, the
 * lab REPL and tools/hf-search.js share them. Needs a global fetch: on
 * qjsm that is fetch.js from /usr/local/lib/quickjs (do not replace
 * QUICKJS_MODULE_PATH without that directory).
 */
import fs from "fs";
import path from "path";
import process from "process";

/* the lab helpers (openModel, image, help, ...) become globals for the
 * JavaScript lines; a static import, a dynamic one from the running
 * main module waits forever (lab.js imports this file back) */
import "./lab.js";

if(typeof fetch == "undefined") await import("fetch");

export const API = "https://huggingface.co";

/* tasks the audio and music presets search */
export const audioTasks = ["audio-classification", "audio-to-audio", "text-to-audio", "voice-activity-detection", "automatic-speech-recognition", "text-to-speech"];
export const musicTasks = ["audio-classification", "audio-to-audio", "text-to-audio"];

/* variants that are not the default pick: they run, but are half precision
 * or quantized (int8 and friends) and lose some accuracy */
const lowPrecision = /(fp16|float16|f16|int8|uint8|q4|q8|bnb4|quantized|_q\b)/i;

/* @param {string} url
 * @param {string} [token]  access token, default $HF_TOKEN
 * @returns {Promise<Response>}  rejects with the status on an error */
export async function get(url, token = process.env.HF_TOKEN) {
  // qjsm only: a reused connection gives a response without headers, so a
  // gzip body stays compressed. a fresh connection per request keeps them
  const request = () => fetch(url, { keepAlive: false, headers: token ? { Authorization: `Bearer ${token}` } : {} });
  // one retry, a connection is now and then closed before the answer
  const res = await request().catch(request);

  if(!res.ok) throw new Error(`${url}: ${res.status} ${res.statusText}`);

  return res;
}

/* every file of a repository with its size
 * @param {string} id  owner/name
 * @returns {Promise<{file: string, size: number}[]>} */
export async function repoFiles(id) {
  const info = await (await get(`${API}/api/models/${id}?blobs=true`)).json();

  return (info.siblings || []).map(s => ({ file: s.rfilename, size: s.size || 0 }));
}

/* files that are not model weights, code, images, audio or video */
const heavy = /\.(onnx|onnx_data|bin|safetensors|pt|pth|ckpt|h5|msgpack|gguf|ggml|ot|tflite|pb|npz|npy|zip|tar|gz|py|png|jpe?g|gif|webp|mp[34]|wav|flac|ogg|mid|git[a-z]*)$/i;

/* the files that belong to a model next to the weights: config, tokenizer, vocabulary, labels, processor
 * settings, ... - everything small at the repository root and in the directory of the .onnx file
 * @param {{file: string, size: number}[]} all  repoFiles(id)
 * @param {string} onnx  repository path of the .onnx file
 * @returns {string[]} */
export function companions(all, onnx) {
  const sub = path.dirname(onnx);

  return all
    .filter(({ file, size }) => {
      const d = path.dirname(file);
      const b = path.basename(file);

      return (d == "." || d == sub) && !heavy.test(b) && !/^(\.|README|LICENSE|NOTICE)/i.test(b) && size <= 64 * 1048576;
    })
    .map(f => f.file);
}

/* .onnx files of a repository with size, precision guess and external data flag
 * @param {string} id  owner/name
 * @returns {Promise<{file: string, size: number, fp32: boolean, data: boolean}[]>} */
export async function files(id) {
  const info = await (await get(`${API}/api/models/${id}?blobs=true`)).json();
  const sib = info.siblings || [];
  const data = new Set(sib.filter(s => /\.onnx_data$/.test(s.rfilename)).map(s => s.rfilename.slice(0, -5)));

  return sib.filter(s => /\.onnx$/.test(s.rfilename)).map(s => ({ file: s.rfilename, size: s.size || 0, fp32: !lowPrecision.test(path.basename(s.rfilename)), data: data.has(s.rfilename) }));
}

/* first prose paragraph of the model card
 * @param {string} id
 * @returns {Promise<string>}  '' when there is no card */
export async function describe(id) {
  let text;

  try {
    text = await (await get(`${API}/${id}/raw/main/README.md`)).text();
  } catch(e) {
    return "";
  }

  text = text
    .replace(/\r\n?/g, "\n")
    .replace(/^\s*---\n[\s\S]*?\n---[ \t]*(\n|$)/, "")
    .replace(/<[^>]*>/g, " ")
    .replace(/!\[[^\]]*\]\([^)]*\)/g, "");

  for(const para of text.split(/\n\s*\n/)) {
    const p = para
      .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1")
      .replace(/[*_`]/g, "")
      .replace(/\s+/g, " ")
      .trim();

    if(p.length > 30 && !/^(#|\||---|[-*] |```|<)/.test(para.trim())) return p.length > 240 ? p.slice(0, 237) + "..." : p;
  }

  return "";
}

/* Search the Hub for models that ship ONNX files.
 * @param {object} [o]
 * @param {string} [o.q]       search words
 * @param {string|string[]} [o.task]  pipeline tag(s)
 * @param {string} [o.tag]     extra tag, e.g. 'music'
 * @param {string} [o.author]
 * @param {string} [o.sort]    downloads (default), likes, lastModified
 * @param {number} [o.limit]   models per query, default 10
 * @param {number} [o.maxMb]   drop files larger than this
 * @param {boolean} [o.fp32]   drop float16 and quantised files
 * @param {boolean} [o.desc]   fetch descriptions, default true
 * @param {boolean} [o.audio]  all audio tasks
 * @param {boolean} [o.music]  music tag plus music tasks
 * @returns {Promise<object[]>}  { id, url, task, downloads, likes, description, files } */
export async function search(o = {}) {
  const { q, author, sort = "downloads", limit = 10, maxMb, fp32, desc = true } = o;
  const queries = [];
  const seen = new Map();
  const found = [];

  for(const task of [].concat(o.task || [])) queries.push({ task });
  if(o.audio) for(const task of audioTasks) queries.push({ task });
  if(o.music) {
    queries.push({ tag: "music" });
    for(const task of musicTasks) queries.push({ task, tag: "music" });
  }
  if(!queries.length) queries.push({});

  for(const { task, tag } of queries) {
    /* built by hand: URLSearchParams.toString() throws "'replace' is not defined" on a space in this qjsm */
    const p = [
      ["filter", "onnx"],
      ["sort", sort],
      ["direction", "-1"],
      ["limit", String(limit)],
    ];

    if(q) p.push(["search", q]);
    if(task) p.push(["filter", task]);
    if(tag) p.push(["filter", tag]);
    if(author) p.push(["author", author]);

    for(const m of await (await get(`${API}/api/models?${p.map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join("&")}`)).json()) if(!seen.has(m.id)) seen.set(m.id, m);
  }

  const list = [...seen.values()].sort((a, b) => (b[sort] > a[sort] ? 1 : b[sort] < a[sort] ? -1 : 0)).slice(0, queries.length > 1 ? limit * 2 : limit);

  /* details and cards of all hits at once, the Hub answers them in parallel */
  const rows = await Promise.all(
    list.map(async m => {
      let [f, description] = await Promise.all([files(m.id), desc ? describe(m.id) : ""]);

      if(fp32) f = f.filter(x => x.fp32);
      if(maxMb) f = f.filter(x => x.size <= maxMb * 1048576);

      return f.length ? { id: m.id, url: `${API}/${m.id}`, task: m.pipeline_tag, downloads: m.downloads, likes: m.likes, description, files: f } : null;
    }),
  );

  for(const r of rows) if(r) found.push(r);

  return found;
}

const mb = n => (n / 1048576).toFixed(1);

/* terminal/widgets is optional, a plain bar stands in when it is not installed */
let widgetBar;

try {
  ({ progressBar: widgetBar } = await import("terminal/widgets"));
} catch(e) {}

const bar = (fraction, width) => (widgetBar ? widgetBar(fraction, width, { style: { fg: "green" } }) : "#".repeat(Math.round(fraction * width)).padEnd(width, "."));

/* Read a response body chunk by chunk; on a terminal draw a progress bar.
 * @param {Response} res
 * @param {number} [expect]  size in bytes when the server sends no content-length
 * @returns {Promise<Uint8Array>} */
async function readBody(res, expect = 0) {
  const total = +(res.headers.get("content-length") || 0) || expect;
  const tty = process.stdout.isTTY && (!total || total > 262144);
  const reader = res.body && res.body.getReader ? res.body.getReader() : null;
  const t0 = Date.now();
  const chunks = [];
  let got = 0,
    last = 0;

  if(!reader) return new Uint8Array(await res.arrayBuffer());

  const draw = () => {
    const sec = Math.max((Date.now() - t0) / 1000, 0.001);
    const cols = process.stdout.columns || 80;
    const tail = `${total ? `${Math.min(100, Math.floor((got * 100) / total))}%  ` : ""}${mb(got)}${total ? `/${mb(total)}` : ""} MB  ${mb(got / sec)} MB/s`;
    const width = Math.max(10, Math.min(50, cols - tail.length - 4));

    process.stdout.write(`\r\x1b[K  ${total ? bar(got / total, width) : ""} ${tail}`);
  };

  for(;;) {
    const { done, value } = await reader.read();

    if(done) break;

    chunks.push(value);
    got += value.length;

    if(tty && Date.now() - last > 100) {
      last = Date.now();
      draw();
    }
  }

  if(tty) process.stdout.write("\r\x1b[K");

  const buf = new Uint8Array(got);
  let at = 0;

  for(const c of chunks) {
    buf.set(c, at);
    at += c.length;
  }

  return buf;
}

/* Fetch one model file, its external data and the small config/tokenizer files next to it.
 * @param {string} id  owner/name
 * @param {object} [o]
 * @param {string} [o.file]  repository path, default: the smallest fp32 .onnx
 * @param {string} [o.out]   cache root, default 'models'
 * @returns {Promise<{path: string, dir: string, files: string[]}>}  path of the .onnx */
export async function download(id, o = {}) {
  const { out = "models" } = o;
  const all = await files(id);
  let pick;

  if(o.file) pick = all.find(f => f.file == o.file) || { file: o.file };
  else pick = all.filter(f => f.fp32).sort((a, b) => a.size - b.size)[0];

  if(!pick) throw new Error(`${id}: no fp32 .onnx file, pass { file }`);

  const dir = path.join(out, id.replace("/", "--"));
  const need = [pick.file];
  const all2 = await repoFiles(id).catch(() => []);
  const extras = all2.length ? companions(all2, pick.file) : ["config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"];
  const written = [];

  if(pick.data) need.push(pick.file + "_data");

  /* labels, preprocessing settings and tokenizer files, when the repository has them */
  for(const extra of extras) if(extra != pick.file && !need.includes(extra) && !fs.existsSync(path.join(dir, extra))) need.push(extra);

  for(const f of need) {
    const to = path.join(dir, f);

    if(fs.existsSync(to)) {
      written.push(to);
      console.log(`cached   ${mb(fs.statSync(to).size).padStart(8)} MB  ${f}`);
      continue;
    }

    const url = `${API}/${id}/resolve/main/${f}`;
    const expect = f == pick.file && pick.size ? ` (expecting ${mb(pick.size)} MB)` : "";

    console.log(`fetching ${f} ...${expect}`);

    let res;

    try {
      res = await get(url);
    } catch(e) {
      if(extras.includes(f)) {
        console.log(`skip     ${f} (not in repo)`);
        continue;
      }

      console.log(`FAILED   ${f}: ${e.message}`);
      console.log(`  url: ${url}`);
      throw e;
    }

    const buf = await readBody(res, f == pick.file ? pick.size : 0);

    console.log(`fetched  ${mb(buf.length).padStart(8)} MB  ${f}`);
    console.log(`  url: ${url}`);

    fs.mkdirSync(path.dirname(to), { recursive: true });
    fs.writeFileSync(to, buf);
    written.push(to);
  }

  return { path: path.join(dir, pick.file), dir, files: written };
}

const usage = `usage: qjsm lab/ort-shell.js [command [args]]

  (none), repl   interactive shell, type .help inside
  DIRECTIVE ...  run one directive and exit, with or without the dot:  search audio --limit 3
  source FILE    run a script of directives and exit
  help [NAME]    details of one directive (also NAME --help)
  -h, --help     this text

Sound directives need qjs-sound (sndfile, samplerate), .classify also ort.
This file is a library: import { search, files, describe, download } from './ort-shell.js'.
  search(o)          o: q, task, tag, author, sort, limit, maxMb, fp32, desc, audio, music
  files(id)          [{ file, size, fp32, data }]
  repoFiles(id)      [{ file, size }] every file of the repository
  describe(id)       first paragraph of the model card
  download(id, o)    o: file, out; also fetches _data, config.json, preprocessor_config.json, tokenizer files and every other small file next to the model (companions())
  get(url, token)    authenticated fetch, token defaults to $HF_TOKEN
From the command line: search and download here, or tools/hf-search.js --help.
`;

const replHelp = {
  search: `.search [words] [--task T] [--audio] [--music] [--author A] [--sort S] [--limit N] [--max-mb N] [--fp32] [--no-desc]
    search the Hub for ONNX models; the hits are numbered, a number can stand for the id in later directives.
    Options not given come from .set. Lines without a dot are JavaScript, not a search:
    search({ q: 'segmentation', fp32: true }) or .search segmentation do the same.`,
  list: ".list\n    print the last search result again",
  files: ".files ID|N\n    the .onnx files of a model: size, precision guess, +data for external weights, and resolve URL",
  describe: ".describe ID|N\n    first paragraph of the model card",
  download: ".download ID|N [FILE] [--out DIR]\n    fetch the smallest fp32 .onnx (or FILE) with its _data, config and tokenizer files into models/<owner>--<name>/",
  weights:
    ".weights [separation|piano] [--dir D]\n    the models of examples/unmask-narration.js and piano-transcribe.js: download the original checkpoint and convert it to ONNX (python with torch, $ORT_PYTHON). No set lists what is there. Default directory $ORT_WEIGHTS_DIR or models",
  sound: ".sound FILE\n    header of a sound file read with sndfile: container, sample format, channels, rate, length",
  convert:
    ".convert IN OUT [--rate N] [--mono] [--from S] [--seconds S] [--float]\n    read IN and write OUT with sndfile; the format follows the extension of OUT (wav, flac, ogg, opus, aiff, w64, caf)",
  classify: ".classify FILE [MODEL.onnx] [--offset S] [--seconds S] [--top N]\n    run an audio tagger on a sound file; MODEL defaults to the one the last .download fetched",
  demo: ".demo [1|2|3|4] [--option value ...]\n    one demo per use case of doc/AM-DNN-CASES.md: 1 jam (bigram baseline writes a .mid), 2 transcribe (aubio notes against a known melody), 3 mix (band, phase and dynamics advice on a mix with an injected fault), 4 synth (the trained synth-params model guesses a patch). No number lists them. Output goes to out/demo/; options are the demo's own, e.g.  .demo 3 --fault phase",
  compose:
    ".compose [--patch 0,33,48] [--drums] [--from FILE.mid] [--events N] [--bpm N] [--temp T] [--top-p P] [--top-k K] [--seed N] [--out PATH] [--play] [--fetch]\n    make music with skytnt/midi-model-tv2o-medium: from instruments (GM programs on channels 0, 1, ..., plus drums) or as the continuation of a .mid file; writes PATH.mid and renders PATH.wav with fluidsynth (default out/midi-model/compose). --fetch downloads the model first (940 MB), --play plays the result. The model stays loaded between calls, so the second one starts at once. .set soundfont FILE picks the soundfont.",
  mine: ".mine\n    your own models from lab/mine.json: weights file and whether it exists, size, age, the steps, running jobs",
  train: ".train NAME [args]\n    run the train step of a model in the background (log in out/lab/jobs/); follow it with .log, .jobs, stop it with .stop",
  run: ".run NAME STEP [args]\n    run any step of a model (dataset, train, test, eval, use, ...); background steps detach, the others print their output",
  use: ".use NAME [args]\n    run the use step of a model in front, e.g.  .use synth-params cello.wav --refine 200",
  jobs: ".jobs\n    background steps that are running",
  log: ".log NAME STEP [N]\n    last N lines (default 20) of a background step",
  stop: ".stop NAME STEP\n    end a running background step",
  inspect: ".inspect NAME\n    tensors and meta of an .nnw model, inputs and outputs of an .onnx one",
  register:
    '.register NAME weights=PATH [description=TEXT] [train=CMD] [use=CMD] ...\n    add or change an entry of lab/mine.json; STEP=CMD makes a step, STEP+=CMD a background step (CMD in one word or quoted with ")',
  forget: ".forget NAME\n    remove an entry from lab/mine.json (files stay)",
  source:
    ".source FILE\n    run a script file: directives, or JavaScript on lines without a dot; # starts a comment; stops at the first error.\n    A bare name is looked up in lab/hf-scripts/ (with or without .hf), so  .source music  runs lab/hf-scripts/music.hf",
  set: ".set [NAME VALUE]\n    default options for .search: fp32 (true/false), maxMb, limit, sort, author, desc, out (download dir); no argument shows them",
  help: ".help [DIRECTIVE]\n    this list, or the details of one directive",
  quit: ".quit\n    leave (also .exit and ^D)",
};

/* directives that change only the running shell */
const shellOnly = new Set(["set", "quit", "exit"]);

const shellQuote = a => (/^[\w.\/=:,+@%-]+$/.test(a) ? a : `'${a.replace(/'/g, "'\\''")}'`);

/* the usage text with one line per directive that runs from the command line */
function commandUsage() {
  const lines = Object.entries(replHelp)
    .filter(([name]) => !shellOnly.has(name))
    .map(([, help]) => `  ${help.split("\n")[0].slice(1)}`);

  return usage.replace("Sound directives", `directives:\n${lines.join("\n")}\n\n$&`);
}

const shellDir = import.meta.url.replace(/^file:\/\//, "").replace(/[^/]*$/, "");
const scriptsDir = `${shellDir}hf-scripts/`;

/* names of the example scripts next to this file, without the .hf */
function scriptNames() {
  try {
    return fs
      .readdirSync(scriptsDir)
      .filter(f => f.endsWith(".hf"))
      .map(f => f.slice(0, -3))
      .sort();
  } catch(e) {
    return [];
  }
}

/* paths that start with the typed text, relative to the current directory; directories end in / */
function pathMatches(typed) {
  const slash = typed.lastIndexOf("/");
  const dirPart = typed.slice(0, slash + 1);
  const base = typed.slice(slash + 1);
  const real = (dirPart.startsWith("~/") ? (process.env.HOME || "") + dirPart.slice(1) : dirPart) || ".";
  let names;

  try {
    names = fs.readdirSync(real);
  } catch(e) {
    return [];
  }

  return names
    .filter(n => n.startsWith(base) && (base.startsWith(".") || !n.startsWith(".")))
    .sort()
    .map(n => {
      let dir = false;

      try {
        dir = fs.statSync(real == "." ? n : `${real.replace(/\/$/, "")}/${n}`).isDirectory();
      } catch(e) {}

      return dirPart + n + (dir ? "/" : "");
    });
}

/* directives whose arguments are sound files or paths */
const takesPath = new Set([".sound", ".convert", ".classify", ".source"]);

/**
 * Tab completion for the shell, in the readline completer shape.
 * @param {string} line  the text before the cursor
 * @returns {[string[], string]}  the candidates and the part of the line they replace
 *
 * A directive name at the start of the line; after .source the example scripts that
 * ship with the shell (installed ones included) and paths relative to the current
 * directory; after .sound, .convert and .classify paths. */
export function complete(line) {
  const space = line.search(/\s/);

  if(space < 0)
    return [
      Object.keys(replHelp)
        .concat(["exit"])
        .map(k => "." + k)
        .filter(k => k.startsWith(line)),
      line,
    ];

  const directive = line.slice(0, space);
  const typed = line.slice(line.search(/\S+$/) >= 0 ? line.search(/\S+$/) : line.length);

  if(!takesPath.has(directive)) return [[], typed];

  let hits = pathMatches(typed);

  if(directive == ".source" && !typed.includes("/")) hits = [...new Set([...scriptNames().filter(n => n.startsWith(typed)), ...hits])];

  return [hits, typed];
}

/* the history file: $ORT_SHELL_HISTORY, else ort-shell/history in $XDG_STATE_HOME (~/.local/state) */
const historyFile = process.env.ORT_SHELL_HISTORY || path.join(process.env.XDG_STATE_HOME || path.join(process.env.HOME || ".", ".local/state"), "ort-shell/history");
const historySize = 1000;

/* the last search and model, kept so that a hit number and .classify work in
 * a later run */
const stateFile = path.join(path.dirname(historyFile), "state.json");

function loadState() {
  try {
    return JSON.parse(fs.readFileSync(stateFile, "utf8"));
  } catch(e) {
    return {};
  }
}

function saveState(fields) {
  try {
    fs.mkdirSync(path.dirname(stateFile), { recursive: true });
    fs.writeFileSync(stateFile, JSON.stringify({ ...loadState(), ...fields }));
  } catch(e) {}
}

/* lines of the history file, newest first (the order readline keeps them in) */
function loadHistory() {
  try {
    return fs.readFileSync(historyFile, "utf8").split("\n").filter(Boolean).slice(-historySize).reverse();
  } catch(e) {
    return [];
  }
}

/* add one line to the end of the file (this qjsm has no appendFileSync), keeping the last historySize lines; a
 * history that cannot be written is not worth an error */
function saveHistory(line) {
  try {
    const old = loadHistory().reverse();

    fs.mkdirSync(path.dirname(historyFile), { recursive: true });
    fs.writeFileSync(historyFile, [...old, line].slice(-historySize).join("\n") + "\n");
  } catch(e) {}
}

/* Interactive shell around search, files, describe and download. */
async function repl(o = {}) {
  const { default: readline } = await import("readline");
  const settings = { limit: 10, fp32: false, desc: true, out: "models" };
  const state = loadState();
  let last = state.hits || [];
  let midi = null;
  let lastModel = state.model || null;
  let runLine = null;
  let depth = 0;

  const ref = a => {
    if(/^\d+$/.test(a)) {
      const m = last[+a - 1];

      if(!m) throw new Error(`no hit number ${a}; run .search first`);

      return m.id;
    }

    if(!/^[^/\s]+\/[^/\s]+$/.test(a || "")) throw new Error("expected owner/name or a hit number");

    return a;
  };

  const show = list => {
    list.forEach((m, i) => {
      console.log(`${String(i + 1).padStart(2)}. ${m.id}  [${m.task || "-"}]  ${m.downloads} downloads, ${m.likes} likes`);
      console.log(`    ${m.url}`);

      if(m.description) console.log(`    ${m.description}`);

      for(const f of m.files.slice(0, 4)) console.log(`    ${mb(f.size).padStart(8)} MB  ${f.file}${f.data ? "  +data" : ""}`);

      if(m.files.length > 4) console.log(`    ... ${m.files.length - 4} more (.files ${i + 1})`);
    });
  };

  const parse = words => {
    const o = { ...settings };
    const q = [];

    for(let i = 0; i < words.length; i++) {
      const w = words[i];

      if(!w.startsWith("--")) q.push(w);
      else if(["fp32", "audio", "music"].includes(w.slice(2))) o[w.slice(2)] = true;
      else if(w == "--no-desc") o.desc = false;
      else if(["task", "author", "sort", "limit", "max-mb"].includes(w.slice(2))) o[w.slice(2).replace(/-(\w)/g, (m, c) => c.toUpperCase())] = words[++i];
      else throw new Error(`unknown option ${w}`);
    }

    return { o: { ...o, limit: +o.limit || 10, maxMb: +o.maxMb || 0, q: q.join(" ") || undefined }, q };
  };

  const directives = {
    async search(args) {
      last = await search(parse(args).o);
      saveState({ hits: last });
      show(last);
      console.log(`${last.length} models`);
    },
    list() {
      show(last);
    },
    async files([a]) {
      const id = ref(a);

      for(const f of await files(id)) {
        console.log(`${mb(f.size).padStart(8)} MB  ${f.file}${f.fp32 ? "" : "  (not fp32)"}${f.data ? "  +data" : ""}`);
        console.log(`  url: ${API}/${id}/resolve/main/${f.file}`);
      }
    },
    async describe([a]) {
      console.log((await describe(ref(a))) || "(no model card text)");
    },
    async download([a, ...rest]) {
      const id = ref(a);
      const o = { out: settings.out };

      for(let i = 0; i < rest.length; i++) {
        if(rest[i] == "--out") o.out = rest[++i];
        else o.file = rest[i];
      }

      const r = await download(id, o);

      saveState({ model: (lastModel = path.resolve(r.path)) });
      for(const f of r.files) {
        const size = fs.existsSync(f) ? fs.statSync(f).size : 0;

        console.log(`${mb(size).padStart(8)} MB  ${f}`);
      }
      console.log(`\nin the lab:  m = openModel('${r.path}')`);
    },
    async weights(args) {
      const w = await import("./weights.js");
      const i = args.indexOf("--dir");
      const dir = i < 0 ? w.weightsDir() : args.splice(i, 2)[1];

      if(!args.length) {
        for(const name in w.SETS)
          for(const f of Object.values(w.modelFiles(name, dir)))
            console.log(`${(fs.existsSync(f) ? `${mb(fs.statSync(f).size)} MB` : "missing").padStart(11)}  ${name.padEnd(10)}  ${f}`);
        return;
      }

      for(const f of w.fetchWeights(args[0], { dir })) console.log(`ready ${f}`);
    },
    async demo([n, ...rest]) {
      const { demo } = await import("./mine.js");

      console.log(demo(n, rest.join(" ")));
    },
    async compose(args) {
      const m = await import("./midi-model.js");
      const o = { out: "out/midi-model/compose", model: `${settings.out}/skytnt--midi-model-tv2o-medium`, ...m.parseComposeArgs(args) };

      if(settings.soundfont && !o.soundfont) o.soundfont = settings.soundfont;

      if(o.fetch) {
        for(const file of m.FILES) {
          if(m.modelFiles(o.model)) break;

          console.log(`fetching ${file} ...`);
          await download(m.REPO, { file, out: settings.out });
        }
      }

      if(!m.modelFiles(o.model)) throw new Error(`the model is not in ${o.model}: .compose --fetch (940 MB), or .download ${m.REPO} ${m.FILES[0]} and ${m.FILES[1]}`);

      if(!midi || midi.dir != o.model) {
        console.log("loading the model ...");
        midi = { dir: o.model, model: m.openMidiModel(o.model, { threads: o.threads }) };
      }

      const t0 = Date.now();

      o.loaded = midi.model;
      o.progress = n => n % 25 == 0 && console.log(`  ${n}/${o.events ?? 256} events, ${((Date.now() - t0) / 1000).toFixed(0)} s`);

      const r = m.compose(o);

      console.log(`${r.made} events after a prompt of ${r.prompt}, ${r.notes} notes, ${r.beats.toFixed(0)} beats, ${r.seconds.toFixed(1)} s to generate`);
      console.log(`wrote ${r.mid}${r.wav ? ` and ${r.wav}` : ""}`);

      if(o.play && r.wav) console.log(`played with ${m.play(r.wav)}`);
    },
    async mine() {
      const { list } = await import("./mine.js");
      const all = list();

      if(!all.length) return console.log("nothing registered, see .help register");

      for(const m of all) {
        const age = m.mtime ? `${Math.round((Date.now() - m.mtime) / 3600000)} h old` : "not trained yet";

        console.log(`${m.name}  ${m.exists ? `${mb(m.size)} MB, ${age}` : "no weights"}  (${m.weights})${m.running.length ? `  RUNNING: ${m.running.join(", ")}` : ""}`);
        console.log(`    ${m.description}`);
        console.log(`    steps: ${m.steps.join(", ")}`);
      }
    },
    async run([name, step, ...rest]) {
      if(!name || !step) throw new Error(".run needs NAME and STEP");

      const { run } = await import("./mine.js");
      const r = run(name, step, rest.join(" "));

      if(r.background) console.log(`${name} ${step} started, pid ${r.pid}, log ${r.log}\n.log ${name} ${step}  follows it, .stop ${name} ${step}  ends it`);
      else {
        console.log(r.output.split("\n").slice(-60).join("\n").trimEnd());
        if(r.code) throw new Error(`${name} ${step} exited with ${r.code}`);
      }
    },
    async train([name, ...rest]) {
      return directives.run([name, "train", ...rest]);
    },
    async use([name, ...rest]) {
      return directives.run([name, "use", ...rest]);
    },
    async jobs() {
      const { list } = await import("./mine.js");
      const running = list().flatMap(m => m.running.map(step => `${m.name} ${step}`));

      console.log(running.length ? running.join("\n") : "no background jobs running");
    },
    async log([name, step, n]) {
      if(!name || !step) throw new Error(".log needs NAME and STEP");

      const { tail } = await import("./mine.js");

      console.log(tail(name, step, +n || 20));
    },
    async stop([name, step]) {
      if(!name || !step) throw new Error(".stop needs NAME and STEP");

      const { stop } = await import("./mine.js");

      console.log(stop(name, step) ? `${name} ${step}: stopped` : `${name} ${step} is not running`);
    },
    async inspect([name]) {
      if(!name) throw new Error(".inspect needs a model name");

      const { inspect, weights } = await import("./mine.js");

      console.log(await inspect(name));

      if(weights(name).kind == "onnx") saveState({ model: (lastModel = weights(name).path) });
    },
    async register([name, ...pairs]) {
      if(!name || !pairs.length) throw new Error(".register NAME weights=PATH [description=TEXT] [STEP=CMD | STEP+=CMD]...");

      const { register } = await import("./mine.js");
      const fields = {};

      for(const pair of o.command?.[0] == "register" ? pairs : pairs.join(" ").match(/[\w+-]+=(?:"[^"]*"|\S+)/g) || []) {
        const [, k, v] = pair.match(/^([\w+-]+)=([\s\S]*)$/) || [];

        if(!k) throw new Error(`not NAME=VALUE: ${pair}`);

        const val = v.replace(/^"|"$/g, "");

        if(k == "weights" || k == "description") fields[k] = val;
        else (fields.steps ||= {})[k.replace(/\+$/, "")] = { cmd: val, ...(k.endsWith("+") ? { background: true } : {}) };
      }

      register(name, fields);
      console.log(`${name} registered`);
    },
    async forget([name]) {
      const { forget } = await import("./mine.js");

      console.log(forget(name) ? `${name} removed from lab/mine.json` : `no model ${name}`);
    },
    async source([name]) {
      if(!name) throw new Error(".source needs a file");

      const file = [name, `${scriptsDir}${name}`, `${scriptsDir}${name}.hf`].find(f => fs.existsSync(f) && fs.statSync(f).isFile());

      if(!file) throw new Error(`${name}: no such script (tried lab/hf-scripts/)`);
      if(depth >= 5) throw new Error(".source nested too deep");

      depth++;

      try {
        for(const line of fs.readFileSync(file, "utf8").split("\n")) {
          const text = line.replace(/(^|\s)#.*$/, "").trim();

          if(!text) continue;

          console.log(`ort> ${text}`);

          if(!(await runLine(text))) throw new Error(`stopped at: ${text}`);
        }
      } finally {
        depth--;
      }
    },
    async sound([file]) {
      if(!file) throw new Error(".sound needs a file");

      const { info } = await import("./audio.js");
      const i = info(file);

      console.log(`${i.container} ${i.subtype}, ${i.channels} channel${i.channels == 1 ? "" : "s"}, ${i.rate} Hz, ${i.frames} frames, ${i.seconds.toFixed(2)} s`);
    },
    async convert([input, output, ...rest]) {
      if(!input || !output) throw new Error(".convert needs IN and OUT");

      const o = {};

      for(let i = 0; i < rest.length; i++) {
        const k = rest[i];

        if(k == "--mono" || k == "--float") o[k.slice(2)] = true;
        else if(["--rate", "--from", "--seconds"].includes(k)) o[k.slice(2)] = +rest[++i];
        else throw new Error(`unknown option ${k}`);
      }

      const { convert } = await import("./audio.js");
      const r = convert(input, output, o);

      console.log(`${r.file}: ${r.channels} channel${r.channels == 1 ? "" : "s"}, ${r.rate} Hz, ${r.seconds.toFixed(2)} s`);
    },
    async classify([file, ...rest]) {
      if(!file) throw new Error(".classify needs a sound file");

      const o = { top: 5 };
      let model = lastModel;

      for(let i = 0; i < rest.length; i++) {
        if(["--offset", "--seconds", "--top"].includes(rest[i])) o[rest[i].slice(2)] = +rest[++i];
        else model = rest[i];
      }

      if(!model) throw new Error("no model: .download one first or pass MODEL.onnx");

      const { open } = await import("./model.js");
      const { classifyAudio } = await import("./tasks.js");

      for(const r of classifyAudio(open(model), file, o)) console.log(`${r.p.toFixed(3)}  ${r.label}`);
    },
    set([k, v]) {
      if(k === undefined) return console.log(JSON.stringify(settings));
      if(!["fp32", "maxMb", "limit", "sort", "author", "desc", "out"].includes(k)) throw new Error(`unknown setting ${k}`);

      settings[k] = v === undefined || v == "false" || v == "" ? (k == "fp32" || k == "desc" ? false : undefined) : v == "true" ? true : v;
      console.log(JSON.stringify(settings));
    },
    help([d]) {
      if(d) {
        d = d.replace(/^\./, "");

        if(!replHelp[d]) throw new Error(`no directive .${d}`);

        return console.log(replHelp[d]);
      }

      console.log("directives:\n");
      for(const k in replHelp) console.log(replHelp[k].split("\n")[0]);
      console.log("\n.help DIRECTIVE gives details; a hit number from the last search can replace owner/name");
    },
    quit() {
      rl.close();
    },
  };

  directives.exit = directives.quit;

  /* a script run from the command line reads no input, so it needs no line editor */
  const rl = o.script || o.command
    ? { closed: true, on() {}, close() {}, prompt() {} }
    : readline.createInterface({ input: process.stdin, output: process.stdout, prompt: "ort> ", completer: complete, history: loadHistory(), historySize, removeHistoryDuplicates: true });
  let chain = Promise.resolve();

  /* one input line, a directive or JavaScript. false after an error
   *
   * words  the line already split, as it comes from the command line */
  const run = async (line, words = line.trim().split(/\s+/).filter(Boolean)) => {
    try {
      if(words.length) {
        const first = words[0].startsWith(".") ? words[0].slice(1) : null;

        if(first === null) {
          /* direct eval, so module functions (search, download, ...) and the shell state are in scope */
          let src = line.trim();
          /* module code is strict: `m = ...` on an undeclared name would throw, so it becomes a global like in the plain qjsm REPL */
          const assign = /^([A-Za-z_$][\w$]*)\s*=(?![=>])/.exec(src);

          if(assign && eval(`typeof ${assign[1]}`) == "undefined") src = "globalThis." + src;

          let v = eval(src);

          if(v instanceof Promise) v = await v;
          if(v !== undefined) console.log(v);
        } else if(directives[first]) await directives[first](words.slice(1));
        else throw new Error(`unknown directive ${words[0]}, try .help`);
      }
    } catch(e) {
      console.log(`error: ${e.message}`);

      return false;
    }

    return true;
  };

  runLine = run;

  rl.on("line", line => {
    if(!o.script && process.stdin.isTTY && line.trim()) saveHistory(line.trim());

    chain = chain.then(async () => {
      await run(line);

      if(!rl.closed) rl.prompt();
    });
  });
  if(o.command) {
    let [name, ...args] = o.command;

    if(!Object.hasOwn(directives, name)) {
      process.stderr.write(commandUsage());
      process.exit(1);
    }

    if(shellOnly.has(name)) {
      process.stderr.write(`.${name} only works inside the shell\n`);
      process.exit(1);
    }

    if(args.includes("--help")) [name, args] = ["help", [name]];
    // these paste their arguments into an sh command line
    else if(["run", "train", "use", "demo"].includes(name)) args = args.map(shellQuote);

    chain = chain.then(async () => process.exit((await run("", [`.${name}`, ...args])) ? 0 : 1));

    return;
  }

  rl.on("close", () => chain.then(() => process.exit(0)));

  if(o.script) {
    chain = chain.then(async () => {
      const ok = await run(`.source ${o.script}`);

      rl.close();
      process.exit(ok ? 0 : 1);
    });

    return;
  }

  console.log("ort-shell: search the Hugging Face Hub for ONNX models, run them, train your own. .help lists the directives; a line without a dot is JavaScript.");
  rl.prompt();
}

if(import.meta.main) {
  const [first, ...args] = process.argv.slice(2);
  const cmd = first?.replace(/^\./, "");
  const id = args[0];

  if(cmd == "-h" || cmd == "--help") process.stdout.write(commandUsage());
  else if(cmd == "source" && id) {
    await repl({ script: id });
    await new Promise(() => {});
  } else if(!cmd || cmd == "repl") {
    await repl();
    await new Promise(() => {});
  } else if(cmd == "sound" && id) {
    const { info } = await import("./audio.js");

    console.log(JSON.stringify(info(id)));
  } else {
    await repl({ command: [cmd, ...args] });
    await new Promise(() => {});
  }

  process.exit(0);
}
