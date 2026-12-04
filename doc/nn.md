# nn/ - models trained in PyTorch, run in JS

The plan and the use cases are in [`AM-DNN-CASES.md`](AM-DNN-CASES.md). The rule: **train in PyTorch, export one
file, run it with no native code** (`nn/nn.js`, qjsm, Node, Bun, Deno) when the model is small, and with
[`ort.so`](native/ort.md) when it is not.

## Layout

| Path | What |
|---|---|
| `nn/nn.js` | The layers (below), the `.nnw` loader, `sample`, `argmax`. Pure JS, no runtime imports. |
| `nn/export.py` | `write_nnw(path, state_dict, meta)`. Needs numpy only (torch tensors are accepted). |
| `nn/nnw.py` | `read_nnw(path)`: `(meta, {name: ndarray})`, memory-mapped. |
| `nn/features.js` | Log-mel front end (radix-2 FFT, real FFT in one half-size transform, mel filterbank). The one definition used for training and inference, never ported to Python. |
| `nn/synths/`, `nn/models/synth-params.js`, `tools/*-synth.js`, `tools/render-dataset.js`, `train/synth-params.py` | The Case 4 model (synth parameters from audio), see [`models/inverse-synth.md`](models/inverse-synth.md). |
| `nn/graph/`, `tests/graph-test.js`, `tools/graph-compare.*`, `tools/engine-blocks.*` | The Case 8 block grammar and its interpreters and the labsound-against-Chrome checks, see [`models/graph-blocks.md`](models/graph-blocks.md). |
| `tests/nn-test.js` | Every layer against numpy references (`tests/nn/make-fixtures.py` writes `tests/nn/nn-test.nnw`). |
| `tests/nn-features-test.js` | FFT against a DFT, the mel band of a sine, the label roundtrip. |

## The `.nnw` file

All integers little endian. `"NNW1"`, `uint32` header length, a JSON header padded with spaces to a multiple of 4,
then float32 data with every tensor on a 4-byte boundary. The header is
`{ "meta": {...}, "tensors": { name: { "shape": [...], "offset": bytes } } }`, offsets from the start of the blob.
`meta` carries everything the JS side must not hard-code: the feature config, the parameter spec, normalisation
(means and stds are tensors), vocabularies. Datasets use the same format (`features`, `labels`, `midi`).

```python
from export import write_nnw
write_nnw('model.nnw', model.state_dict(), meta={'hidden': 64})
```

```js
import * as nn from './nn/nn.js';
const w = nn.loadWeights(buffer);                    // buffer: ArrayBuffer of the file
const gru = nn.Recurrent.from(w, 'rnn', 'gru', { bidirectional: true });
const { y, state } = gru.forward(frames);            // frames: Float32Array [T * in]
```

## Layers

All take the PyTorch parameter layout, so a `state_dict` loads without reshaping; batch is always 1 and a
sequence is `[T, features]` row-major.

| Layer | Notes |
|---|---|
| `Linear.from(w, prefix)` | `forward(x, rows)`, `weight` `[out, in]`. |
| `Embedding.from` | `forward(ids)`, throws `RangeError` for an id out of range. |
| `LayerNorm.from` | `eps` argument, default 1e-5. |
| `Conv1d.from(w, prefix, {stride, padding, dilation})` | input `[T, inCh]`, weight `[outCh, inCh, k]`. |
| `Recurrent.from(w, prefix, 'gru' \| 'lstm', {bidirectional})` | torch gate order (r,z,n and i,f,g,o), several layers, `forward(x, state)` continues from `state` (`initialState()`), which is how a realtime loop steps frame by frame. |
| `apply(x, 'relu' \| 'tanh' \| 'sigmoid' \| 'silu' \| 'gelu')`, `softmax(x, out, temperature)`, `sample(logits, {temperature, topK, rng})`, `argmax` | |

Not there yet: attention. Case 5 needs it, and runs on `ort.so` instead.

## Speed (measured 2026-11-26)

This `qjsm` runs about 7 M simple loop iterations per second, so a model costs roughly what its multiply-adds say
at a few M per second: the 360 k-parameter conv model of Case 4 (about 2.3 M MAC) took 1.7 s per inference while the
machine was busy rendering. Pure JS is fine for features, small MLPs and a single GRU step; a transformer or a conv net
on images belongs on `ort.so`.

## Case 4

The workflow (dataset, training, evaluation, matching a recording) and the results are in
[`models/inverse-synth.md`](models/inverse-synth.md). `data/` and `out/` are git-ignored; the venv
`~/.venvs/audio-ml` has PyTorch with CUDA and numpy.

## Quirks found

- `qjsm`'s `os.seek(fd, 0, os.SEEK_END)` returned 0 here; the tests read files with `std.open`, `seek`, `tell`.
