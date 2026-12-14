/*
 * mine.js - the models you train yourself: list, train, use, follow the jobs.
 *
 * lab/mine.json is the registry. An entry names the weights file and the
 * steps that make and use it: each step is a shell command run from the
 * project root, {args} is replaced by what you type after the step name.
 * A step with "background": true (dataset, train, eval) runs detached,
 * logs to out/lab/jobs/<name>.<step>.log and can be followed and stopped;
 * the others (test, use) run in front and return their output.
 *
 *   { "my-model": { "description": "...", "weights": "out/my.onnx",
 *       "steps": { "train": { "cmd": "python train/my.py {args}", "background": true },
 *                  "use": { "cmd": "qjsm tools/my.js {args}", "help": "FILE" } } } }
 *
 * A .onnx weights file also opens as a Model, a .nnw file is inspected
 * with nn/nn.js. Quickjs only (child_process).
 */
import fs from "fs";
import path from "path";
import { execSync } from "child_process";

const here = import.meta.url.replace(/^file:\/\//, "").replace(/[^/]*$/, "");
/* in the source tree the registry is lab/mine.json and steps run from the project root; an installed lab
 * (no mine.json next to it, nn/ is installed too) keeps the registry in ~/.config/qjs-ort/mine.json and runs steps from the directory
 * it was started in */
const inTree = fs.existsSync(path.join(here, "mine.json"));
const root = inTree ? path.resolve(here, "..") : process.cwd();
const registry = process.env.LAB_REGISTRY || (inTree ? path.join(here, "mine.json") : path.join(process.env.XDG_CONFIG_HOME || path.join(process.env.HOME || ".", ".config"), "qjs-ort/mine.json"));
const jobsDir = path.join(root, "out/lab/jobs");

const read = () => {
  try {
    return JSON.parse(fs.readFileSync(registry, "utf8"));
  } catch(e) {
    return {};
  }
};

const write = r => {
  fs.mkdirSync(path.dirname(registry), { recursive: true });
  fs.writeFileSync(registry, JSON.stringify(r, null, 2) + "\n");
};
const quote = s => `'${String(s).replace(/'/g, "'\\''")}'`;
const jobFile = (name, step, ext) => path.join(jobsDir, `${name}.${step}.${ext}`);

/* is the background job of a step still running; its pid, or 0 */
function pidOf(name, step) {
  let pid;

  try {
    pid = +fs.readFileSync(jobFile(name, step, "pid"), "utf8").trim();
  } catch(e) {
    return 0;
  }

  try {
    execSync(`kill -0 ${pid} 2>/dev/null`);
  } catch(e) {
    return 0;
  }

  return pid;
}

function entry(name) {
  const e = read()[name];

  if(!e) throw new Error(`no model "${name}" in lab/mine.json, see .mine`);

  return e;
}

/* @returns {{ name: string, description: string, weights: string, exists: boolean, size: number, mtime: Date|null, steps: string[], running: string[] }[]} */
export function list() {
  return Object.entries(read()).map(([name, e]) => {
    const w = path.resolve(root, e.weights || "");
    const st = e.weights && fs.existsSync(w) ? fs.statSync(w) : null;

    return {
      name,
      description: e.description || "",
      weights: e.weights,
      exists: !!st,
      size: st ? st.size : 0,
      mtime: st ? new Date(st.mtimeMs) : null,
      steps: Object.keys(e.steps || {}),
      running: Object.keys(e.steps || {}).filter(s => pidOf(name, s)),
    };
  });
}

/**
 * Run a step of a model.
 * @param {string} name
 * @param {string} step   dataset, train, test, eval, use, ... whatever the entry defines
 * @param {string} [args] replaces {args} in the command
 * @returns {{ background: true, pid: number, log: string } | { background: false, code: number, output: string }} */
export function run(name, step, args = "") {
  const s = (entry(name).steps || {})[step];

  if(!s) throw new Error(`${name} has no step "${step}" (it has: ${Object.keys(entry(name).steps || {}).join(", ") || "none"})`);

  if(s.background && pidOf(name, step)) throw new Error(`${name} ${step} is already running (pid ${pidOf(name, step)}), .stop ${name} ${step} first`);

  fs.mkdirSync(jobsDir, { recursive: true });

  const script = jobFile(name, step, "sh");
  const log = jobFile(name, step, "log");

  fs.writeFileSync(script, `cd ${quote(root)}\n${s.cmd.replace("{args}", args)}\nstatus=$?\necho "== exit $status"\nexit $status\n`);

  if(s.background) {
    /* execSync does not hand back captured output on qjsm, so the shell writes the pid to a file */
    execSync(`setsid sh ${quote(script)} > ${quote(log)} 2>&1 < /dev/null & echo $! > ${quote(jobFile(name, step, "pid"))}`);

    const pid = +fs.readFileSync(jobFile(name, step, "pid"), "utf8").trim();

    return { background: true, pid, log };
  }

  let code = 0;

  try {
    execSync(`sh ${quote(script)} > ${quote(log)} 2>&1 < /dev/null`);
  } catch(e) {
    code = e.status ?? 1;
  }

  return { background: false, code, output: fs.readFileSync(log, "utf8") };
}

/* last n lines of a job log
 * @returns {string} */
export function tail(name, step, n = 20) {
  const log = jobFile(name, step, "log");

  if(!fs.existsSync(log)) throw new Error(`no log for ${name} ${step}`);

  return fs.readFileSync(log, "utf8").split("\n").filter(Boolean).slice(-n).join("\n");
}

/* @returns {boolean} true when a job was running and got the signal */
export function stop(name, step) {
  const pid = pidOf(name, step);

  if(!pid) return false;

  /* the job runs in its own session, so its whole group goes */
  execSync(`kill -TERM -- -${pid} 2>/dev/null || kill -TERM ${pid}`);

  return true;
}

/* @param {string} name
 * @param {object} fields  description, weights, steps
 * @returns {object} the entry */
export function register(name, fields) {
  const r = read();

  r[name] = { ...(r[name] || {}), ...fields };
  write(r);

  return r[name];
}

/* @returns {boolean} */
export function forget(name) {
  const r = read();
  const had = name in r;

  delete r[name];
  write(r);

  return had;
}

/* The weights file with how to open it.
 * @returns {{ name: string, path: string, kind: 'onnx'|'nnw'|'other', exists: boolean }} */
export function weights(name) {
  const e = entry(name);
  const p = path.resolve(root, e.weights || "");

  return { name, path: p, kind: p.endsWith(".onnx") ? "onnx" : p.endsWith(".nnw") ? "nnw" : "other", exists: fs.existsSync(p) };
}

/* Tensors and meta of an .nnw file (nn/nn.js format), or the inputs and outputs of an .onnx.
 * @returns {Promise<string>} */
export async function inspect(name) {
  const w = weights(name);

  if(!w.exists) throw new Error(`${w.path} does not exist yet, train it first (.train ${name})`);

  if(w.kind == "onnx") {
    const { open } = await import("./model.js");

    return open(w.path).describe();
  }

  if(w.kind == "nnw") {
    const { loadWeights } = await import(path.join(root, "nn/nn.js"));
    const nn = loadWeights(new Uint8Array(fs.readFileSync(w.path)).buffer);
    const lines = Object.entries(nn.tensors).map(([k, t]) => `  ${k}: [${t.shape.join(", ")}]`);

    return `${path.basename(w.path)}: ${lines.length} tensors\n${lines.join("\n")}\nmeta: ${JSON.stringify(nn.meta).slice(0, 300)}`;
  }

  return `${w.path}: ${fs.statSync(w.path).size} bytes`;
}

/* the four use-case demos of doc/AM-DNN-CASES.md, lab/demos/case*.js; results land in out/demo/ of the project root
 * (the directory the shell started in, when installed)
 * @param {string} [n]  1 to 4, none lists them
 * @param {string} [args]  the demo's own options
 * @returns {string}  what the demo printed */
export function demo(n, args = "") {
  const dir = path.join(here, "demos");
  const names = fs.existsSync(dir)
    ? fs
        .readdirSync(dir)
        .filter(f => /^case\d/.test(f))
        .sort()
    : [];

  if(!names.length) throw new Error(`no demos in ${dir}`);

  if(!n) return names.map(f => `${f.slice(4, 5)}  ${f.slice(6, -3).padEnd(11)} qjsm ${path.join(dir, f)}`).join("\n");

  const file = names.find(f => f.startsWith(`case${n}-`));

  if(!file) throw new Error(`no demo ${n}, there are ${names.map(f => f.slice(4, 5)).join(", ")}`);

  fs.mkdirSync(path.join(root, "out/demo"), { recursive: true });

  const log = path.join(root, "out/demo", `${file.slice(0, -3)}.log`);
  let code = 0;

  try {
    execSync(`cd ${quote(root)} && qjsm ${quote(path.join(dir, file))} ${args} > ${quote(log)} 2>&1 < /dev/null`);
  } catch(e) {
    code = e.status ?? 1;
  }

  const out = fs.readFileSync(log, "utf8").trimEnd();

  if(code) throw new Error(out || `demo ${n} exited with ${code}`);

  return out;
}
