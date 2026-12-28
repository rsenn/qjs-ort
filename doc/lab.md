# lab: a playground for ONNX models

New to this? [`GUIDE.md`](GUIDE.md) walks through it step by step; this page is the reference.

Search the Hugging Face Hub, download a model, inspect it, run it on an image or a sound and look at the result,
from the REPL or from a script. Quickjs only (OpenCV, sndfile, samplerate, ort).

```sh
qjsm -i lab/lab.js            # REPL, helpers are globals, help() lists them
qjsm lab/lab.js script.js     # a script with the same globals
qjsm tools/hf-search.js --help
qjsm lab/ort-shell.js        # search shell with .directives, .help inside
```

`QUICKJS_MODULE_PATH` must hold the build directory, the `.so` directory and `/usr/local/lib/quickjs` (it holds
`fetch.js`; setting the variable replaces the default path).

## A session

```js
await find('classifier', { task: 'image-classification', fp32: true, maxMb: 50 })
m = await fetchModel('docling-project/DocumentFigureClassifier-v2.5')   // models/<owner>--<name>/
info(m)                      // inputs, outputs, labels from config.json
probe(m)                     // zero input run, timing, output statistics
tasks.classify(m, 'a.jpg')   // [{ label, index, p }]
r = tasks.segment(u2netp, 'a.jpg'); image.show(r.overlay)
```

## Modules (`lab/`)

| File | Content |
|---|---|
| `ort-shell.js` | `search(o)`, `files(id)`, `describe(id)`, `download(id, o)`; data only, no printing. `o.audio` and `o.music` search the audio tasks. `download` also fetches `config.json`, `preprocessor_config.json` and `<file>_data`. |
| `image.js` | `load`, `save`, `show` (PNG into `$LAB_OUT`, default `out/lab`, opened with `$LAB_VIEWER`, default `xdg-open`), `toBlob(img, { size, mean, std, scale, rgb, layout })`, `plane`, `overlay`. |
| `audio.js` | `loadMono(file, rate)`, `saveWav(file, data, rate)`, `info(file)` (container, sample format, channels, rate, length), `convert(in, out, { rate, mono, from, seconds, float })` (output format from the extension: wav, flac, ogg, opus, aiff, w64, caf). sndfile and samplerate from qjs-sound. |
| `model.js` | `Model`: `inputs`, `outputs`, `labels`, `describe()`, `fakeInputs(o)`, `run(feed, repeat)`, `summarize(outputs)`; `stats`, `topK`, `softmax`. |
| `trace.js` | `trace(mask, w, h, o)`: outlines of a probability map (threshold) or a label map (`labels: true`, one colour per label) as SVG paths: `findContours`, `approxPolyDP`, optional Bézier smoothing, holes as sub paths with `fill-rule: evenodd`, half-pixel correction so the outline sits at the pixel edge. `{ size: [W, H] }` resizes a probability map to the image first. Returns `{ paths: [{ d, area, label, polygons }], svg({ fill, opacity, href, stroke }) }`; `saveSvg(file, svg)`. |
| `tasks.js` | `classify`, `segment`, `classifyAudio`, `vectorize` (segment, then trace at the image's size). Layout and size come from the model's input, mean and std from `preprocessor_config.json`, else ImageNet; any of them can be passed in the options. |

Float16 models cannot be fed yet (no float16 tensor), `--fp32` and `{ fp32: true }` leave them out.
Tests: `tests/lab-test.js` (offline).

## The shell (`ort-shell.js`)

`qjsm lab/ort-shell.js` starts (installed: `ort-shell`) a line shell: `.search [words] [--task T] [--audio] [--music] [--fp32] [--max-mb N]`
(text without a dot is a search too), `.list`, `.files ID|N`, `.describe ID|N`, `.download ID|N [FILE]`,
`.sound FILE`, `.convert IN OUT [--rate N] [--mono] [--from S] [--seconds S] [--float]`, `.classify FILE [MODEL] [--offset S] [--seconds S]` (sound files through sndfile, loaded on first use; the model defaults to the last download), `.weights [separation|piano] [--dir D]`, `.demo [1-4]`, `.compose [options]`, `.source FILE`, `.set NAME VALUE` (defaults such as fp32, limit, out), `.help [DIRECTIVE]`, `.quit`. Hits are numbered and a number
stands for the id in later directives. Piped input works. Tab completes directive names, after `.source` the example
scripts (the installed ones too) and paths relative to the current directory, after `.sound`, `.convert` and
`.classify` paths; a second Tab lists the candidates. The up and down arrows walk through the history of earlier lines, kept across sessions in `~/.local/state/ort-shell/history` (`$XDG_STATE_HOME`, or `$ORT_SHELL_HISTORY` for another file; the last 1000 lines, scripts and pipes are not recorded).

Every directive but `set` and `quit` also runs from the command line, with or without the dot: `ort-shell search audio --limit 3`, then `ort-shell files 1`. The last search and model are kept in `~/.local/state/ort-shell/state.json`, so a hit number and `.classify` work in a later run.

## Audio

`tasks.classifyAudio(m, file, { offset, seconds, top })` was checked with `mispeech/ced-tiny` (AudioSet tagger, 527
labels, 6 MB, waveform input at 16 kHz): two WAV tracks came out as Music (0.75, 0.91) and a login chime as
Music / Electric piano. The scores are the model's sigmoid outputs (multi-label), not a distribution.

## Narration and piano

```sh
qjsm lab/ort-shell.js                  # ort> .weights piano
                                       # ort> .weights separation
qjsm examples/unmask-narration.js talk.m4a      # talk.{narration,no-narration,other}.wav
qjsm examples/piano-transcribe.js piano.wav     # piano.mid
```

`--help` lists the options. `.weights` downloads the original PyTorch checkpoints and converts them to ONNX into
`models/` under the current directory (or `--dir`, `$ORT_WEIGHTS_DIR`); `.weights` alone lists what is there. The conversion runs
`tools/export-htdemucs.py` / `export-piano.py` and needs a python (`$ORT_PYTHON`) with `torch`, `onnx`, `onnxscript`
and `demucs` or `piano_transcription_inference`. The four separation graphs are 293 MB each, the piano graph 154 MB.

| File | Content |
|---|---|
| `pcm.js` | `decode(file, rate, channels)` through ffprobe and ffmpeg, soxr resampling, mono as the mean of the channels; `writeWav`. |
| `weights.js` | where the models live, checkpoint download with md5 check, export. |
| `separate.js` | `separate(mix, models, { sources, shifts, overlap })`, a port of demucs `apply_model`. |
| `transcribe.js` | `transcribe(session, audio)` and `midiFile(events)`, a port of `piano_transcription_inference`. |

`examples/unmask-narration.js --shifts 4 --overlap 0.5` are the usual demucs settings. On a 55 s clip they took 80 s
on a GPU; `--shifts 0` took 2 min 40 s and 5.3 GB of memory on the CPU. A GPU is used when `ort.so` is built against
the CUDA package of ONNX Runtime.

Licences of the weights (read 2026-12-25), none are part of this repository:

- ported code: `separate.js` and `export-htdemucs.py` from demucs, `transcribe.js` from
  `piano_transcription_inference`, both MIT; the notices are at the end of those files.
- piano: [Zenodo 4034264](https://zenodo.org/records/4034264), CC BY 4.0 (attribution needed when passed on).
- htdemucs_ft: the code is MIT, but the author writes in the [demucs README](https://github.com/adefossez/demucs)
  that the licence of the weights "is not clear" (training data partly for research only). Do not redistribute the
  checkpoints or the converted `.onnx` files.

## Contours and vector output

Models that give a mask or an edge map (`u2netp`, SAM variants, `opencv/edge_detection_dexined`, ...) plus `trace`
is the vectorization route: `r = tasks.vectorize(m, 'a.jpg', { smooth: true, epsilon: 2, minArea: 100 });
saveSvg('out/lab/a.svg', r.traced.svg({ fill: '#e33', opacity: 0.6, href: 'file:///path/a.jpg' }))`.
An edge map is thresholded like any probability map but gives thin outlines; thin them first (skeleton) if you want
centre lines instead of filled shapes. `tests/trace-test.js` checks area, holes, scaling and labels on synthetic masks.

## Scripts for the shell

`.source NAME` runs the directives of a file, one per line, `#` starts a comment, it stops at the first error and the
lines are echoed. A bare NAME is looked up in `lab/hf-scripts/` (with or without `.hf`). `qjsm lab/ort-shell.js source NAME`
runs one without the interactive shell (exit status 1 after an error). Examples in `lab/hf-scripts/`:

| Script | What it does |
|---|---|
| `music.hf` | models tagged music, text-to-audio and audio-to-audio, fp32 only, up to 200 MB |
| `audio-taggers.hf` | small audio classifiers and AudioSet taggers |
| `edge-detection.hf` | edge, line art, mask and salient-object models for `lab/trace.js` |
| `image-models.hf` | small image classification, segmentation, depth and detection models |
| `try-ced-tiny.hf` | sound directives and the Hub together: `.sound`, `.convert` to a 16 kHz excerpt, `.download mispeech/ced-tiny`, `.classify` |

## Your own models (`lab/mine.js`, `lab/mine.json`)

The registry `lab/mine.json` lists the models you train yourself: the weights file and the steps that make and use
it. A step is a shell command run from the project root, `{args}` is replaced by what you type after the step
name; `"background": true` steps (dataset, train, eval) run detached, log to `out/lab/jobs/<name>.<step>.log`
and can be followed and stopped. `synth-params` (Case 4) is registered; adding another is `.register`.

| Directive | Does |
|---|---|
| `.mine` | the registered models: weights, size, age, steps, running jobs |
| `.train NAME [args]` | the train step in the background |
| `.run NAME STEP [args]` | any step; `.use NAME [args]` is the use step in front |
| `.jobs`, `.log NAME STEP [N]`, `.stop NAME STEP` | follow and end background steps |
| `.inspect NAME` | tensors and meta of an `.nnw`, inputs and outputs of an `.onnx` (an `.onnx` also becomes the model of `.classify`) |
| `.register NAME weights=PATH description="..." train+="CMD" use="CMD"` | add or change an entry (`STEP=CMD` in front, `STEP+=CMD` in the background); `.forget NAME` removes it |

```
.mine
.train synth-params --epochs 5
.log synth-params train
.use synth-params cello.wav --refine 200
```

## Demos of the four music/sound cases (`.demo`)

`.demo` lists them, `.demo N [options]` runs one (files in `out/demo/` of the current directory; an install carries the demos, `nn/` and the trained model). Each is a script in
`lab/demos/` that also runs alone: `qjsm lab/demos/case3-mix.js --fault phase`. Only Case 4 has a trained model; for
Cases 1 to 3 the demo is the **baseline** that `AM-DNN-CASES.md` says the future model has to beat.

| Demo | Shows | Options |
|---|---|---|
| `.demo 1` jam | bigram over (interval, length) tokens, primed with a played bar, continued in key; notes in key, range, repetition, copy rate; writes `case1-jam.mid/.wav` | `--seed --bars --temp --bpm` |
| `.demo 2` transcribe | aubio `notes` on a rendered melody with known truth (or on `FILE.wav`): note F1 raw and with aubio's constant lag removed; writes `case2-notes.mid` | `--seed --noise DB --detune CENTS` |
| `.demo 3` mix | per-second octave-band levels, L/R correlation, crest factor, clipping; threshold rules print advice with time range and band; a fault (`mud`, `harsh`, `phase`, `squash`, `none`) is injected between 4 s and 8 s | `--fault --seed` |
| `.demo 4` synth | the `synth-params` model guesses a random STK patch from its sound: truth against guess, log-mel distance against random patches (about 20 s); writes target and match `.wav` | `--seed --midi --refine N` |

## Composing with midi-model-tv2o-medium (`midi-model.js`, `.compose`)

`lab/midi-model.js` runs `skytnt/midi-model-tv2o-medium` (two ONNX networks, event tokens, key/value cache) and
has the tokenizer, a MIDI file reader and writer and the fluidsynth call: `openMidiModel(dir)`, `promptRows`,
`notesToRows`, `model.generate(rows, opts)`, `detokenize`, `writeMidi`, `readMidi`, `renderWav`, `play`, and
`compose(opts)` that does the whole job. `examples/midi-model.js` is the command line version, `.compose` the shell
one (same options, `--fetch` downloads the 940 MB, `--play` plays). `tests/midi-model-test.js` checks tokenizer and files
without the model. Needs `fluidsynth` and a General MIDI soundfont for the `.wav`. Details, the soundfont trap and
ideas: [`midi-model.md`](midi-model.md).
