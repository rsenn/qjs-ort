/*
 * ort-web.mjs - the qjs-ort API on top of onnxruntime-web
 *
 * exports: Session, Tensor, version, providers, env
 * needs:   a browser or node, and the bare specifier onnxruntime-web
 *          (import map in a page, node_modules in node)
 *
 * async: Session.create() and session.run() return Promises, the native
 * module is synchronous. Scripts for both runtimes use
 * `await Session.create(src)` and `await session.run(feeds)`.
 */

import * as ortw from 'onnxruntime-web';

/* element types the native Tensor accepts, with the data array each needs */
const ARRAYS = {
  float32: Float32Array,
  float64: Float64Array,
  int32: Int32Array,
  int64: BigInt64Array,
  uint8: Uint8Array,
  bool: Uint8Array,
};

const LEVELS = ['verbose', 'info', 'warning', 'error', 'fatal'];
const GRAPH = { disable: 'disabled', basic: 'basic', extended: 'extended', all: 'all' };
const BACKENDS = ['wasm', 'webgpu', 'webnn'];

const WRAP = Symbol('wrap');
let wrapTensor;
let webTensor;

/*
 * Tensor: a typed, shaped block of numbers, as in the native module
 *
 * ```js
 * new Tensor('float32', new Float32Array(3), [3])
 * ```
 *
 *   string  type  element type name, same set as native
 *   Array   data  matching typed array, not copied (string: Array, copied)
 *   Array   dims  non-negative integers, product must equal data.length
 *
 * throws TypeError for a bad type or data, RangeError for bad dims.
 */
export class Tensor {
  #type;
  #data;
  #dims;
  #web;

  static {
    wrapTensor = (web) => new Tensor(WRAP, web);

    // the onnxruntime-web tensor, built on first use, shares the data
    webTensor = (t) => (t.#web ??= new ortw.Tensor(t.#type, t.#data, t.#dims));
  }

  constructor(type, data, dims) {
    const ctor = ARRAYS[type];
    let size = 1;

    // internal: wrap an onnxruntime-web output tensor, data is the tensor
    if(type === WRAP) {
      this.#web = data;
      this.#type = data.type;
      this.#data = data.data;
      this.#dims = [...data.dims];
      return;
    }

    if(type !== 'string' && !ctor) throw new TypeError(`unknown tensor type '${type}'`);

    if(type === 'string') {
      if(!Array.isArray(data)) throw new TypeError('string tensor needs an Array of strings');

      for(const s of data) {
        if(typeof s !== 'string') throw new TypeError('string tensor element is not a string');
        if(s.includes('\0')) throw new TypeError('string tensor element has a NUL byte');
      }

      data = [...data];
    } else if(data === null || typeof data !== 'object' || data.constructor !== ctor)
      throw new TypeError(`tensor type '${type}' needs a ${ctor.name}`);

    if(!Array.isArray(dims)) throw new TypeError('dims must be an Array');

    for(const d of dims) {
      if(!Number.isInteger(d) || d < 0) throw new RangeError('dims must be non-negative integers');
      size *= d;
    }

    if(size !== data.length) throw new RangeError(`dims product ${size} does not match data length ${data.length}`);

    this.#type = type;
    this.#data = data;
    this.#dims = [...dims];
  }

  get type() {
    return this.#type;
  }

  get dims() {
    return [...this.#dims];
  }

  get data() {
    return this.#type === 'string' ? [...this.#data] : this.#data;
  }

  get [Symbol.toStringTag]() {
    return 'Tensor';
  }
}

const CREATE = Symbol('create');

/* shape entries are numbers, or names of symbolic dimensions */
function metadata(list, names) {
  if(!list) return names.map((name) => ({ name, type: undefined, dims: undefined }));

  return list.map((m) => ({
    name: m.name,
    type: m.isTensor && m.type in ARRAYS ? m.type : m.isTensor && m.type === 'string' ? 'string' : undefined,
    dims: m.isTensor ? m.shape.map((d) => (typeof d === 'number' ? d : -1)) : undefined,
  }));
}

/* map the native option names to the onnxruntime-web ones */
function sessionOptions(options) {
  const out = {};
  const { intraOpThreads, interOpThreads, graphOptimization, logLevel, providers } = options ?? {};
  const eps = [];

  for(const [key, value] of [['intraOpNumThreads', intraOpThreads], ['interOpNumThreads', interOpThreads]]) {
    if(value === undefined) continue;
    if(!Number.isInteger(value) || value < 0) throw new RangeError(`${key} must be a non-negative integer`);
    if(value) out[key] = value;
  }

  if(graphOptimization !== undefined) {
    if(!(graphOptimization in GRAPH)) throw new TypeError(`unknown graphOptimization '${graphOptimization}'`);
    out.graphOptimizationLevel = GRAPH[graphOptimization];
  }

  if(logLevel !== undefined) {
    if(!LEVELS.includes(logLevel)) throw new TypeError(`unknown logLevel '${logLevel}'`);
    out.logSeverityLevel = LEVELS.indexOf(logLevel);
  }

  if(providers !== undefined) {
    if(!Array.isArray(providers)) throw new TypeError('providers must be an Array');

    for(const p of providers) {
      const name = typeof p === 'string' ? p : p?.name;

      if(typeof name !== 'string') throw new TypeError('provider must be a name or { name, ...options }');
      if(name !== 'cpu' && !BACKENDS.includes(name)) throw new Error(`execution provider '${name}' is not in this build`);

      eps.push(name === 'cpu' ? 'wasm' : typeof p === 'string' ? p : { ...p });
    }
  }

  // wasm is always the last fallback, as cpu is native
  if(!eps.some((p) => (p.name ?? p) === 'wasm')) eps.push('wasm');

  out.executionProviders = eps;

  return out;
}

/*
 * Session: a loaded model
 *
 * ```js
 * const session = await Session.create(urlOrBytes, options)
 * const out = await session.run({ input: tensor })
 * ```
 *
 *   string|ArrayBuffer|TypedArray  src      model URL (fetched), or its bytes
 *   object                         options  as native, providers name
 *                                           the web backends: wasm,
 *                                           webgpu, webnn, cpu is wasm
 *
 * async: there is no sync constructor, new Session() throws TypeError.
 * Errors from onnxruntime-web are plain Error without a code.
 */
export class Session {
  #s;
  #inputNames;
  #outputNames;
  #inputs;
  #outputs;
  #released = false;

  constructor(token, s) {
    if(token !== CREATE) throw new TypeError('use await Session.create(), the browser cannot load a model synchronously');

    this.#s = s;
    this.#inputNames = [...s.inputNames];
    this.#outputNames = [...s.outputNames];
    this.#inputs = metadata(s.inputMetadata, this.#inputNames);
    this.#outputs = metadata(s.outputMetadata, this.#outputNames);
  }

  static async create(src, options) {
    let model = src;

    if(ArrayBuffer.isView(src)) model = new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
    else if(src instanceof ArrayBuffer) model = new Uint8Array(src);
    else if(typeof src !== 'string') throw new TypeError('model must be a URL string, an ArrayBuffer or a typed array');

    // a subclass gets its own instance, a detached call uses Session
    const C = typeof this === 'function' && (this === Session || this.prototype instanceof Session) ? this : Session;

    return new C(CREATE, await ortw.InferenceSession.create(model, sessionOptions(options)));
  }

  get inputNames() {
    return [...this.#inputNames];
  }

  get outputNames() {
    return [...this.#outputNames];
  }

  get inputs() {
    this.#check();
    return this.#inputs.map((m) => ({ ...m, dims: m.dims && [...m.dims] }));
  }

  get outputs() {
    this.#check();
    return this.#outputs.map((m) => ({ ...m, dims: m.dims && [...m.dims] }));
  }

  get [Symbol.toStringTag]() {
    return 'Session';
  }

  #check() {
    if(this.#released) throw new Error('session released');
  }

  /*
   * run: run the model, every input present and no others
   *
   *   object  feeds        input name to Tensor
   *   Array   outputNames  output names wanted, default all
   *
   * returns a Promise of an object, output name to Tensor.
   * throws TypeError for a missing or unknown name or a non-Tensor.
   */
  async run(feeds, outputNames) {
    const web = {};
    const out = {};
    let fetches;
    let result;

    this.#check();

    if(feeds === null || typeof feeds !== 'object') throw new TypeError('feeds must be an object');

    for(const name of Object.keys(feeds))
      if(!this.#inputNames.includes(name)) throw new TypeError(`unknown input '${name}'`);

    for(const name of this.#inputNames) {
      if(!(name in feeds)) throw new TypeError(`missing input '${name}'`);
      if(!(feeds[name] instanceof Tensor)) throw new TypeError(`input '${name}' is not a Tensor`);

      web[name] = webTensor(feeds[name]);
    }

    if(outputNames !== undefined) {
      if(!Array.isArray(outputNames)) throw new TypeError('outputNames must be an Array');

      for(const name of outputNames)
        if(!this.#outputNames.includes(name)) throw new TypeError(`unknown output '${name}'`);

      fetches = outputNames;
    } else fetches = this.#outputNames;

    result = await this.#s.run(web, fetches);

    for(const name of fetches) out[name] = wrapTensor(result[name]);

    return out;
  }

  /* free the model now, later run, inputs and outputs throw */
  release() {
    if(this.#released) return;

    this.#released = true;
    this.#s.release().catch(() => {});
  }
}

export const version = ortw.env.versions?.common ?? ortw.env.versions?.web;

/* backends this page can use, wasm always */
export const providers = ['wasm', ...(globalThis.navigator?.gpu ? ['webgpu'] : [])];

/* onnxruntime-web env, for env.wasm.wasmPaths and the like */
export const env = ortw.env;
