# ort - ONNX Runtime for QuickJS

> The API as implemented in `quickjs-ort.c`; what is still planned is listed under "Planned" below and in
> `TODO.md`. Update this page with every API change.

```js
import * as ort from 'ort';
import { Session, Tensor } from 'ort';
```

Native module `ort` (`ort.so`), built on the ONNX Runtime C API (`onnxruntime_c_api.h`). Names follow the other
ONNX Runtime bindings (onnxruntime-node, Python, Rust, Go).

## Module

| Export | |
|---|---|
| `ort.version` | The ONNX Runtime version string, `OrtGetApiBase()->GetVersionString()`, e.g. `'1.32.0'`. |
| `ort.providers` | Array of the execution providers this build of ONNX Runtime has, as ONNX Runtime names them (`'CPUExecutionProvider'`, `'CUDAExecutionProvider'`, ...). Empty only when the library cannot tell. |
| `Tensor`, `Session` | The classes below. |

## Tensor

A typed, shaped block of numbers. Inputs wrap a typed array without copying; outputs of `Session.run()` own the
memory ONNX Runtime allocated.

```js
new Tensor(type, data, dims)
```

| Argument | |
|---|---|
| `type` | Element type name. Supported: `'float32'`, `'float64'`, `'float16'`, `'bfloat16'`, `'int32'`, `'int64'`, `'uint8'`, `'int8'`, `'int16'`, `'uint16'`, `'uint32'`, `'uint64'`, `'bool'`, `'string'`. |
| `data` | The matching typed array (`Float32Array` for `'float32'`; `Float64Array` for `'float64'`; `Float16Array` for `'float16'`; `Uint16Array` holding the raw bits for `'bfloat16'` (there is no bfloat16 array); `Int32Array` for `'int32'`; `BigInt64Array` for `'int64'`; `Uint8Array` for `'uint8'` and `'bool'`; `Int8Array` for `'int8'`; `Int16Array`, `Uint16Array`, `Uint32Array` for `'int16'`, `'uint16'`, `'uint32'`; `BigUint64Array` for `'uint64'`). It is **not copied**: writing to it changes the tensor, and the tensor keeps it alive. For `'bool'` the data is a `Uint8Array` with values 0 or 1. For `'int64'` the data is a `BigInt64Array`. |
| | `'string'` is the exception: `data` is an `Array` of strings (UTF-8 in the tensor), one per element, and it **is copied**; the tensor keeps no reference to the array. A non-string element or a string with a NUL byte is a `TypeError`, a length that does not match `dims` a `RangeError`. |
| `dims` | Array of non-negative integers. The product must equal `data.length`, else `RangeError`. `[]` is a scalar (one element). |

| Member | |
|---|---|
| `tensor.type` | The element type name, e.g. `'float32'`. |
| `tensor.dims` | A new plain `Array` of numbers each time. |
| `tensor.data` | For a `'string'` tensor a new `Array` of strings each time (changing it does not change the tensor). Otherwise a typed array over the tensor's memory, no copy. For an input tensor it is the array passed to the constructor. For an output tensor a new view each time, and it keeps the tensor alive, so it stays valid after the tensor object is gone. Copy with `.slice()` when the result must outlive the next `run`. |
| `tensor[Symbol.toStringTag]` | `'Tensor'`. |

Errors: wrong `type` name or a `data` that is not the typed array the type needs: `TypeError`. Dims that do not
match `data.length`, or a negative dim: `RangeError`.

## Session

A loaded model. The CPU execution provider unless `options.providers` names others.

```js
const session = new Session('u2netp.onnx');
```

| Member | |
|---|---|
| `new Session(pathOrBuffer, options?)` | Loads the model from a file path (string) or from an `ArrayBuffer` or typed array holding the model bytes (not copied, the array may change afterwards). Throws `Error` (with `.code`, see Errors) when the file is missing or the bytes are not a model, `TypeError` for any other first argument. |
| `Session.create(pathOrBuffer, options?)` | Static. Same arguments and checks as the constructor, returns a `Promise` of the `Session`. The model loads synchronously and the `Promise` is settled at once; every failure the constructor throws is a rejection instead. Works detached (`const { create } = Session`) and on a subclass. It exists so one script can `await Session.create(...)` here and with the browser shim (`doc/web.md`). |
| `session.inputNames` | `Array` of strings, in model order. |
| `session.outputNames` | `Array` of strings, in model order. |
| `session.inputs` | `Array` of objects `{ name, type, dims }` in model order, one per input. `name` is the input name string. `type` is the element type name from the known type table, or `undefined` when the element type has no row in the table (e.g. `float8e4m3fn`, ...) or the value is not a tensor (a sequence or a map). `dims` is an `Array` of numbers, a dynamic dimension is `-1` as ONNX Runtime reports it, a scalar is `[]`; `undefined` when the value is not a tensor. A new `Array` is returned each time the property is read. |
| `session.outputs` | `Array` of objects `{ name, type, dims }` in model order, one per output. Same semantics as `inputs`. |
| `session.run(feeds, outputNames?)` | Runs the model, synchronously. `feeds` is an object, input name to `Tensor`; every model input must be present, no others. `outputNames` is an array of output names, default all. Returns an object, output name to `Tensor`. |
| `session.release()` | Frees the native session now. Later `run()`, `inputs` and `outputs` throw `Error('session released')`; calling `release()` twice is fine. Without it the garbage collector frees the session. `inputNames` and `outputNames` keep working after release. |
| `session[Symbol.toStringTag]` | `'Session'`. |

```js
const input = new Tensor('float32', new Float32Array(1 * 3 * 320 * 320), [1, 3, 320, 320]);
const out = session.run({ [session.inputNames[0]]: input });
const map = out[session.outputNames[0]];
console.log(map.dims, map.data.length);
```

Options (second argument, an object, all optional; unknown names are ignored):

| Option | |
|---|---|
| `intraOpThreads`, `interOpThreads` | Thread counts, a non-negative integer, `0` is the ONNX Runtime default. `RangeError` otherwise. |
| `graphOptimization` | `'disable'`, `'basic'`, `'extended'` or `'all'` (default). `TypeError` otherwise. |
| `logLevel` | `'verbose'`, `'info'`, `'warning'`, `'error'` or `'fatal'`. `TypeError` otherwise. |
| `providers` | Array of execution providers, in priority order: a name or `{ name, ...options }`. Names: `'cpu'` (always the last fallback, naming it only states the intent), `'cuda'`, `'xnnpack'`, `'nnapi'`, `'coreml'`, `'qnn'`, `'openvino'`. The other properties of an object go to ONNX Runtime as strings under their own names (`{ name: 'cuda', device_id: 1 }`, `{ name: 'xnnpack', intra_op_num_threads: 2 }`); values are strings, numbers or booleans. `nnapi` takes only `flags` (a number). Every provider named must be in the build: there is no silent fallback, the constructor throws the `Error` of ONNX Runtime (with `.code`) for one that is not, `TypeError` for a name this module does not know, a wrong kind of entry or a bad option value. Check `ort.providers` first to choose. |

Planned:

| Member | |
|---|---|
| `session.runAsync(feeds, outputNames?)` | `Promise` version, the model runs on a worker thread; ORT never calls into JS. |
| `IoBinding` | Reuse of output buffers in a realtime loop. |

The model path is UTF-8; on Windows it is converted to the wide string ONNX Runtime wants (compiled, not yet run
there).

## Errors

A failed ONNX Runtime call throws an `Error` whose message is ONNX Runtime's own message and which has a numeric
`code` property, the numeric `OrtErrorCode` of `onnxruntime_error_code.h` (`2` is `ORT_INVALID_ARGUMENT`, `3`
`ORT_NO_SUCHFILE`, `7` `ORT_INVALID_PROTOBUF`, ...; the module does not export the names yet). Mistakes the
binding can see itself are `TypeError` (wrong kind of argument, unknown or missing input name) or `RangeError`
(dims). A call never crashes the process on bad input.

For a tensor of type `'bool'` the data is a `Uint8Array` (one byte per element, 0 or 1) in both
directions; no conversion is done. For a tensor of type `'int64'` the data is a `BigInt64Array`.

## Building and the library

`cmake -B build/... -DBUILD_ORT=ON` fetches a prebuilt ONNX Runtime with `tools/fetch-onnxruntime.sh` when none is
found (`ORT_VERSION` picks the version, default 1.32.0): the NuGet package for `linux-x64` and `linux-arm64`, the
Maven Central AAR for `android-arm64`, `android-arm`, `android-x86_64`, `android-x86` (also what Termux uses,
chosen by the script from `uname`). `-DORT_PREFIX=<dir>` names an existing install (`include/`, `lib/`). The
fetched CPU packages have no CUDA, XNNPACK or NNAPI provider: `options.providers` then throws the `Error` of
ONNX Runtime for it, see `ort.providers` for what is there.

For CUDA (and TensorRT) use the GPU package: `sh tools/fetch-onnxruntime.sh 1.32.0 linux-x64-gpu` unpacks it into
`third_party/onnxruntime-linux-x64-gpu-1.32.0`, configure with `-DORT_PREFIX=` that directory; `cmake --install` then also
installs `libonnxruntime_providers_cuda.so` and `_tensorrt.so` next to `ort.so`. Version 1.32.0 is built for CUDA 13 and
cuDNN 9 (`libcudart.so.13`, `libcublas.so.13`, `libcudnn.so.9` must be found by the dynamic linker). `new Session(file,
{ providers: ['cuda'] })` then runs on the GPU; a model that does not fit in the free video memory fails in `run()` with an
ONNX Runtime allocation error.

## Threads

ONNX Runtime is not used from other threads than the one running the `JSContext`; it runs its own worker
threads internally for a single `run()` but never calls back into JavaScript.

## Example: salient-object matte with u2netp

```js
import { Session, Tensor } from 'ort';
import * as cv from 'opencv';

const session = new Session('models/u2netp.onnx');
const img = cv.imread('photo.jpg');
const blob = cv.blobFromImage(img, 0.019, new cv.Size(320, 320), new cv.Scalar(123.6, 116.2, 103.5), true, false);
const input = new Tensor('float32', blob.data32F, [1, 3, 320, 320]);
const out = session.run({ [session.inputNames[0]]: input });
const prob = out[session.outputNames[0]].data;      // 320 x 320 Float32Array
```

This is what `tests/u2netp-poc.js` does, with the comparison against OpenCV `dnn` added.
