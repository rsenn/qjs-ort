# ort in the browser: `web/ort-web.mjs`

The qjs-ort API on top of [onnxruntime-web](https://www.npmjs.com/package/onnxruntime-web), a plain ES module
(typed arrays in and out, no QuickJS layer). The browser does not compile `quickjs-ort.c`. The page maps the
bare name `ort` to the shim, so a script written for `qjsm` imports the same specifier on both:

```html
<script type="importmap">
{ "imports": {
  "ort": "./ort-web.mjs",
  "onnxruntime-web": "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.bundle.min.mjs"
} }
</script>
<script type="module">
import { Session, Tensor } from 'ort';
const session = await Session.create('model.onnx');
const out = await session.run({ [session.inputNames[0]]: new Tensor('float32', data, dims) });
</script>
```

The shim also runs in node (`npm install` in `web/`), which is how `web/shim-test.mjs` tests it.

## What differs from the native module (`doc/native/ort.md`)

| Native | Shim |
|---|---|
| `new Session(pathOrBuffer, options)` | `await Session.create(urlOrBytes, options)`; `new Session()` throws `TypeError`. A string is a URL the runtime fetches. The native module has `Session.create` too (a `Promise` of the `Session`), so a script written with it runs on both. |
| `session.run()` returns the outputs | returns a `Promise` of them. Write `await session.run(...)` for both runtimes (awaiting the native value is harmless). |
| `options.providers`: `cpu`, `cuda`, ... | `wasm`, `webgpu`, `webnn`; `cpu` means `wasm`, which is always the last fallback. Another name throws `Error`. |
| `ort.providers` | `['wasm']`, plus `'webgpu'` when `navigator.gpu` exists. |
| errors carry a numeric `code` | plain `Error` from onnxruntime-web, no `code`. |
| `Tensor` on `OrtValue` | same constructor, checks, `type`/`dims`/`data`; `data` of an output may be copied by the runtime. |
| - | `ort.env`: the onnxruntime-web `env`, e.g. `env.wasm.wasmPaths`. |

Everything else is as native: `Tensor` types (`float32`, `float64`, `int32`, `int64` as `BigInt64Array`, `uint8`,
`bool` as `Uint8Array`, `string` as an `Array`), `inputNames`, `outputNames`, `inputs`, `outputs` (a symbolic
dimension is `-1`), `release()` and the `Symbol.toStringTag` of both classes. The options `intraOpThreads`,
`interOpThreads`, `graphOptimization` and `logLevel` map to their onnxruntime-web names.

## Tests

- `tests/session-create-test.js`: `Session.create` on native; the same file passes in node when its `'ort'` import is pointed at `web/ort-web.mjs`.
- `node web/shim-test.mjs`: the API against a 85 byte Add model, run in node.
- `web/browser-test.html`: the import map in a real page; serve `web/` over http and open it, the page prints
  `ok <version> <providers> a,b 2,4,6`.
