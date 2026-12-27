# qjs-ort guide for newcomers

This guide takes you from "what is an ONNX model" to finding models on Hugging Face, running them on pictures and
sound, turning masks into vector paths, and training models of your own. Every command here was run on this machine
unless the text says **not tried**. The reference pages are [`native/ort.md`](native/ort.md) (the API),
[`lab.md`](lab.md) (the playground) and [`nn.md`](nn.md) (your own trained models); this guide is the walk-through
that ties them together.

Contents

1. [The idea in five minutes](#1-the-idea-in-five-minutes)
2. [Set it up](#2-set-it-up)
3. [Your first model, by hand](#3-your-first-model-by-hand)
4. [The shell: find, download, run, look](#4-the-shell-find-download-run-look)
5. [Pictures](#5-pictures)
6. [Contours and vector paths](#6-contours-and-vector-paths)
7. [Sound and music](#7-sound-and-music)
8. [Composing music and getting MIDI](#8-composing-music-and-getting-midi)
9. [Train your own models](#9-train-your-own-models)
10. [Choosing a model](#10-choosing-a-model)
11. [Speed, threads, other machines](#11-speed-threads-other-machines)
12. [When something goes wrong](#12-when-something-goes-wrong)
13. [Glossary](#13-glossary)
14. [Where to go next](#14-where-to-go-next)

## 1. The idea in five minutes

A **neural network model** is a recipe plus a pile of numbers (the *weights*) that someone found by training. You feed
it numbers, it computes, numbers come out. What the numbers mean depends on the model: pixels in and "this is a
cat" out, a sound in and a list of tags out, a picture in and a mask of the foreground out.

- **ONNX** (`.onnx`) is a file format for such models. Training happens in PyTorch or similar tools; you export
  one `.onnx` file; anything that speaks ONNX can run it.
- **ONNX Runtime (ORT)** is the engine that runs `.onnx` files, fast, on CPU or a GPU.
- **qjs-ort** (this project) lets a QuickJS script use ORT: `import { Session, Tensor } from 'ort'`.
- A **Tensor** is a block of numbers with a shape, such as `[1, 3, 224, 224]` = 1 picture, 3 colour channels,
  224 x 224 pixels. In JavaScript it is a `Float32Array` plus its `dims`.
- A **Session** is a loaded model. `session.run({ inputName: tensor })` returns `{ outputName: tensor }`.

What you do with it is almost always the same three steps:

```
your data  --(1. preprocess)-->  input tensor  --(2. session.run)-->  output tensor  --(3. postprocess)-->  result
 picture, sound               resize, scale, reorder          the model                 labels, mask, notes
```

Steps 1 and 3 are where beginners get stuck, not step 2. Wrong scaling or channel order gives results that look
random. The `lab/` helpers (section 4) do steps 1 and 3 for the common cases, and section 10 shows where to
find the right settings for any model.

Two more terms you will meet. **Pre-trained** models are downloaded (Hugging Face is the big library of them).
**Self-made** models are the ones you train, as in your music and synth work (section 9). Both end up as files that
run the same way.

## 2. Set it up

You need `qjsm` (QuickJS with the qjs-modules library) and a build of `ort.so`.

```sh
git clone https://github.com/rsenn/qjs-ort && cd qjs-ort
tools/fetch-onnxruntime.sh                                     # downloads the ONNX Runtime library
cmake -B build/x86_64-linux-debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build/x86_64-linux-debug
cmake --install build/x86_64-linux-debug                       # ort.so, the lab and two commands
```

The install puts `ort.so` next to the other QuickJS modules, the lab scripts under `/usr/local/share/qjs-ort/`, and
two commands in `/usr/local/bin`: **`ort-shell`** (section 4) and **`hf-search`** (a one-shot search).

Check that it works:

```sh
qjsm -e 'import("ort").then(o => console.log(o.version, o.providers))'
# 1.32.0 [ 'CPUExecutionProvider' ]
```

**The one setting to understand: `QUICKJS_MODULE_PATH`.** It is the list of directories where `qjsm` looks for
modules, separated by `;`. If you leave it unset, `qjsm` uses its defaults and everything installed is found. If you
set it, **your value replaces the defaults**. That is why the project docs use a longer value when working from the
source tree:

```sh
export QUICKJS_MODULE_PATH="build/x86_64-linux-debug;/usr/local/lib/x86_64-linux-gnu/quickjs;/usr/local/lib/quickjs"
#                            ^ your fresh build      ^ the .so modules (opencv, sndfile, ...)   ^ the .js modules (fetch, ...)
```

Leave out the last entry and `fetch` disappears; leave out the first and you run the installed `ort.so` instead of the
one you just built. When an import fails mysteriously, look at this variable first.

Never start `qjsm` with `-d` here: that opens an interactive shell. `qjsm --dump script.js < /dev/null` prints
memory counts if you want them.

## 3. Your first model, by hand

This is the smallest complete program: a 5 KB model that is in the repository (`examples/gru/`). Run it:

```sh
QUICKJS_MODULE_PATH=build/x86_64-linux-debug qjsm examples/gru/gru-loop.js
```

Read the script next to this walk-through. The parts that matter:

```js
import { Session, Tensor } from 'ort';

const session = new Session('examples/gru/gru-step.onnx');   // load
console.log(session.inputs);    // [{ name: 'x', type: 'float32', dims: [1, 1, 8] }, { name: 'h', ... }]
console.log(session.outputs);   // what comes back

const x = new Tensor('float32', new Float32Array(8), [1, 1, 8]);   // 8 numbers, shape [1, 1, 8]
const h = new Tensor('float32', new Float32Array(16), [1, 1, 16]);
const out = session.run({ x, h });                                  // feed by input name
console.log(out.y.dims, out.y.data);                                // Float32Array of results
```

Things worth knowing from the start:

- `session.inputs` tells you what the model wants. **Always print it first** when you meet a new model. A `dims`
  entry of `-1` is a free dimension (usually the batch size or a length).
- The Tensor does **not** copy your array: change the array and you change the tensor.
- An output tensor's `data` is a view of memory ORT owns. Use `.slice()` to keep a copy past the next `run`.
- `int64` tensors use `BigInt64Array` (`[1n, 2n]`), which surprises people once.
- Float16 (half precision) models cannot be fed yet: JavaScript has no half-float array. Pick another file of the
  same model (section 10).
- This GRU example feeds the new hidden state back in each step. That feedback loop is how a music model that
  plays "one step at a time" works (section 8).

The next section does steps 1 and 3 for you, so you can look at results before writing code.

## 4. The shell: find, download, run, look

`ort-shell` is an interactive prompt for working with models. Start it (the installed command, or from the source
tree `qjsm lab/ort-shell.js`):

```
$ ort-shell
ort-shell: search the Hugging Face Hub for ONNX models, run them, train your own. .help lists the directives.
ort> .help
```

Directives start with a dot. Anything without a dot is a search. **Tab completes** directive names and file paths
(and, after `.source`, the example scripts).

### A first session

```
ort> .set fp32 true                       # skip float16 and quantised files (see section 10)
ort> .set maxMb 60                        # skip big models
ort> .search --task image-classification  # the hits are numbered
ort> .files 1                             # which .onnx files does hit 1 have?
ort> .describe 1                          # first paragraph of its model card
ort> .download 1                          # into models/<owner>--<name>/ with its config files
```

Search tips:

| You want | Type |
|---|---|
| a kind of task | `.search --task audio-classification` (also `image-segmentation`, `depth-estimation`, `object-detection`, `text-to-audio`, `audio-to-audio`, ...) |
| words | `.search edge detection` |
| all audio tasks | `.search --audio`; for music: `.search --music` |
| most-liked first | `.search --task image-classification --sort likes` |
| a particular author | `.search --author onnx-community` |

The Hub has no tag for every idea. "Contour tracing" and "vectorization" are not tasks, so you search by words
and by neighbouring tasks (section 6).

### Ready-made scripts

`.source NAME` runs a file of directives, so a good search can be repeated. Examples that ship with the lab:

```
ort> .source music            # music-related models, fp32, up to 200 MB
ort> .source edge-detection   # models that feed contour tracing
ort> .source try-ced-tiny     # download a 6 MB audio tagger and run it on a sound file
```

`.source try-ced-tiny` is the best first run: it uses `.sound`, `.convert`, `.download` and `.classify` in
one go. The scripts live in `lab/hf-scripts/`; copy one and edit it to make your own. `qjsm lab/ort-shell.js
source NAME` runs one without the prompt (exit status 1 after an error).

### Looking at a model in the lab REPL

The shell finds models; the **lab REPL** works with them in JavaScript. Start it with
`qjsm -i lab/lab.js` (the helpers are globals) and type `help()`:

```js
m = openModel('models/docling-project--DocumentFigureClassifier-v2.5/model.onnx')
info(m)                 // inputs, outputs, labels from config.json
probe(m)                // run once with zeros and print timing and output statistics
tasks.classify(m, 'photo.jpg')           // [{ label, index, p }, ...]
```

`probe` is a good habit before anything else: it proves the model loads and runs, shows the output shape, and
times it.

## 5. Pictures

All picture helpers are in `lab/image.js` and use OpenCV, so pictures are `cv.Mat` in BGR order (OpenCV's habit).

### Classify a picture

```js
m = openModel('models/docling-project--DocumentFigureClassifier-v2.5/model.onnx')
tasks.classify(m, '/path/to/picture.jpg', { top: 3 })
// engineering_drawing 0.72, flow_chart 0.19, full_page_image 0.02    (a circuit sketch, checked here)
```

`classify` reads the model's `preprocessor_config.json` for size, mean and std (falling back to the ImageNet
values) and the layout from the model's input. If you suspect it guessed wrong, pass them:
`tasks.classify(m, file, { size: 256, mean: [0.5, 0.5, 0.5], std: [0.5, 0.5, 0.5] })`.

### Cut out the foreground (segmentation)

```js
u = openModel('/path/to/u2netp.onnx')     // or search --task image-segmentation, e.g. U-2-Netp
r = tasks.segment(u, 'picture.jpg')
image.show(r.overlay)                      // the mask in colour over your picture
image.show(r.plane)                        // the mask alone
```

`image.show` writes a PNG to `out/lab/` and opens it with your desktop viewer (`$LAB_VIEWER` changes the program).
The mask in `r.mask` is a `Float32Array` of `r.w * r.h` numbers, 0 to 1 for a probability, or class numbers when the
model has several classes.

### Doing the conversion yourself

`image.toBlob(img, { size, mean, std, scale, rgb, layout })` returns `{ data, dims }`. Make the tensor with
`new Tensor('float32', data, dims)`. The options are the preprocessing facts of section 10.

## 6. Contours and vector paths

You asked how to turn pictures into outlines and SVG. There is no ready-made "picture to SVG" model, so it is two
steps, and you control both:

```
picture --(a model)--> mask or edge map --(classical tracing)--> polygons --> SVG paths
          segmentation, edges           findContours, approxPolyDP         <path d="M...">
```

### The tracing half (built)

`lab/trace.js` takes a mask and returns paths:

```js
r = tasks.segment(u, 'picture.jpg')
t = trace(r.mask, r.w, r.h, { size: [r.overlay.cols, r.overlay.rows], smooth: true, epsilon: 2, minArea: 100 })
t.paths.length                                  // how many shapes
saveSvg('out/lab/shape.svg', t.svg({ fill: '#e33', opacity: 0.6 }))
```

Or in one call: `tasks.vectorize(u, 'picture.jpg', { smooth: true, epsilon: 2 })`, which gives `{ svg, traced }`.

The options, in plain words:

| Option | Means | Try |
|---|---|---|
| `threshold` | cut level: pixels at or above are "inside". Default: halfway between the lowest and highest value. | raise it for tighter shapes |
| `size: [W, H]` | the size of your picture; the mask is stretched to it first so paths come out in picture pixels. | always pass your picture's size |
| `epsilon` | how much the outline may be simplified, in pixels. Bigger = fewer points, rougher shape. | 1 to 3 |
| `minArea` | drop shapes smaller than this many pixels (kills speckle). | 50 to 500 |
| `smooth` | write curves (Bezier) instead of straight segments. | `true` |
| `labels: true` | the mask holds class numbers; trace each class on its own, one colour each. | for multi-class segmentation |

Holes work: a ring is one path with two parts, drawn with `fill-rule: evenodd`.

If you want the picture behind the shapes in the SVG, pass a `file://` address: `t.svg({ href: 'file:///path/pic.jpg' })`.
(A bare path shows in a browser but not in every converter.)

### The model half (what to try)

| Model kind | What you get | Where to look |
|---|---|---|
| Salient-object segmentation (U-2-Net) | one foreground mask | works, tried: `u2netp` |
| Edge detection (DexiNed) | an edge map, thin lines | `opencv/edge_detection_dexined` (45 MB) found, **not tried** |
| SAM-style mask generators | masks for objects | `Xenova/slimsam-*` found, **not tried**; they need two models (encoder and decoder) and a point or box prompt |
| Line-art vectorizers | vector output of clean line drawings | `nopperl/marked-lineart-vectorizer` found, **not tried**; read its model card first |

`ort> .source edge-detection` lists these. A caveat that matters: an edge map is thin lines, and tracing a thin line
gives a thin filled sliver, not a centre line. If you want single centre lines (plotter work), thin the edges
(skeletonise) before tracing. That step is **not built yet** (it is on the TODO list); the qjs-opencv docs mention a
skeletonisation helper (`doc/algorithms.md` there) that would be the starting point.

## 7. Sound and music

Sound files go through `lab/audio.js` (qjs-sound's `sndfile` and `samplerate`). In the shell:

```
ort> .sound song.wav                                     # WAV PCM_16, 2 channels, 44100 Hz, 213 s
ort> .convert song.wav clip.flac --mono --rate 16000 --from 30 --seconds 10
```

`.convert` reads any format sndfile knows and writes by the extension of the output (wav, flac, ogg, opus, aiff,
w64, caf). Many audio models want **mono at 16 kHz**, which is why the line above exists.

### Tag what you hear

```
ort> .download mispeech/ced-tiny          # 6 MB, 527 AudioSet tags, takes a 16 kHz waveform
ort> .classify clip.flac --top 5
0.709  Music
0.264  New-age music
0.229  Electric piano
```

Two things to understand about these numbers:

- AudioSet taggers are **multi-label**: a sound can be "Music" and "Piano" and "Electric piano" at once, so the
  scores do not add up to 1. Read each as "how sure the model is of this tag".
- The model reads a window (default 10 s). Use `--offset 40 --seconds 10` to look at another part of a long file.

The same in code: `tasks.classifyAudio(m, 'clip.flac', { offset: 40, seconds: 10, top: 5 })`.

### Other audio ideas, and their status

| Idea | Status |
|---|---|
| Tag audio (genre, instruments, events) | works (`ced-tiny`; try `.source audio-taggers` for others) |
| Transcribe audio to notes (MIDI) | works for piano (`examples/piano-transcribe.js`); other instruments: **not tried** |
| Find the pitch and onsets of a monophonic sound | `aubio` module works already (used in `tools/match-synth.js`) |
| Separate stems (vocals, drums) | works (`examples/unmask-narration.js`, `htdemucs_ft`) |
| Generate audio from text (Stable Audio) | found, large and split into several `.onnx` files; **not tried**, expect work |

The two that work need their models converted once (`.weights piano`, `.weights separation`, python with torch), see
[lab.md](lab.md#narration-and-piano) for that and for the licences of the weights:

```sh
qjsm examples/unmask-narration.js talk.m4a                 # talk.{narration,no-narration,other}.wav
qjsm examples/piano-transcribe.js talk.other.wav           # talk.other.mid
```

## 8. Composing music and getting MIDI

This section is mostly the plan: what is built is the GRU loop of section 3, the cases in `AM-DNN-CASES.md` and the
downloaded model below. It answers "how would a model that composes end up as a MIDI file".

**A composing model usually outputs tokens**, small integers that stand for musical events. A typical vocabulary:

```
note_on 60   time_shift 120   note_off 60   velocity 80   ...      (event style)
bar   position 4   pitch 62   velocity 80   duration 2    ...      (REMI style)
```

The model never "plays". It predicts a probability for each possible next token; you pick one (`sample()` in
`nn/nn.js`), append it to the sequence and feed the sequence back. Repeat for as many steps as you want music.

Turning tokens into MIDI is then bookkeeping, in three small pieces:

1. **Detokenizer**: walk the tokens with a clock. Time tokens advance the clock; a note event becomes a note
   `{ start, duration, pitch, velocity }`. Models make slightly invalid sequences (a note off with no note on): ignore
   those, and close notes still open at the end.
2. **MIDI writer**: a standard MIDI file is a header (`MThd`: format 1, e.g. 480 ticks per quarter note) and
   tracks (`MTrk`) of events with delta times. About 60 lines of JavaScript.
3. **Playback**: write the file, or use `portmidi.so` (already in your module directory) to play the notes live.

Models that output **audio** (Stable Audio style) have no MIDI inside: you transcribe afterwards with a
transcription model (section 7). Expect it to lose drums and fine dynamics.

**`skytnt/midi-model-tv2o-medium` is built** (`lab/midi-model.js`, `examples/midi-model.js`, `.compose` in the shell): a
MIDI event transformer of two ONNX networks (822 MB and 117 MB), its tokenizer ported to JavaScript, the key/value
cache fed back between steps, and fluidsynth to render the result. It makes about 10 events per second on the CPU.

```
ort> .compose --fetch --patch 0,33,48 --drums --events 300 --seed 3 --play     # trio with drums, 940 MB the first time
ort> .compose --from song.mid --events 200 --temp 0.9                           # continue a MIDI file
```

An event is a note (start, length, pitch, velocity, channel), a program change, a controller or a tempo.
`--events` counts new events, a few per beat for a trio. `--seed` repeats a piece, `--temp` and `--top-k` make it
tamer or wilder. With `--from` the model keeps the instruments of the file. The result is `PATH.mid` and `PATH.wav`
(default `out/midi-model/compose`); fluidsynth needs a General MIDI soundfont (`$SOUNDFONT`, or `.set soundfont FILE`).
The model stays loaded between `.compose` calls, so only the first one pays the load time.

The suggested order for building this, smallest first:

1. `lab/midi.js` with `writeMidi(notes, file)` and `readMidi(file)`; test by writing a scale and opening it in a player.
2. Your own tiny token model (Case 1 in `AM-DNN-CASES.md`): train a GRU on a folder of MIDI files, run it with
   `nn/nn.js` or ORT, write the result with `writeMidi`.
3. A downloaded model with a foreign tokenizer: done for `midi-model-tv2o-medium`, see above.

## 9. Train your own models

The rule of this project: **train in PyTorch, run in JavaScript**. Training is the slow part and needs numpy and
PyTorch; running needs only qjsm. Two file formats carry a model across:

| Format | Use it when | Runs with |
|---|---|---|
| `.nnw` | the model is small (a few layers, up to a few MB) | `nn/nn.js`, pure JavaScript, also in Node, Bun, Deno |
| `.onnx` | the model is larger or uses many layer types | `ort.so` (qjs-ort) |

### The loop

```
1. make data       render or collect examples            tools/render-dataset.js (synth case)
2. train           PyTorch, on the GPU if you have one   train/synth-params.py
3. export          write .nnw (or torch.onnx.export)     nn/export.py: write_nnw(path, state_dict, meta)
4. check           same inputs, compare with PyTorch     tests/synth-params-test.js (differences about 1e-5)
5. use             load in JS, predict, post-process     tools/match-synth.js
```

Step 4 is the one beginners skip and regret: run a few inputs through PyTorch and through your JavaScript path and
compare. A model that "works" but disagrees at 1e-2 is usually a preprocessing difference.

### The worked example: Case 4 (a sound to synth parameters)

You have this one already. A model looks at the log-mel spectrum of a note and guesses the 18 parameters of an STK
synth patch; a search then refines the guess (`doc/nn.md`, `doc/AM-DNN-CASES.md`).

```
ort> .mine                                  # lists it, with weights, age and steps
ort> .train synth-params --epochs 5         # background job; ends when done
ort> .jobs
ort> .log synth-params train 20             # last 20 lines of the training log
ort> .use synth-params cello.wav --refine 200 --peak -9
```

`.use` runs `tools/match-synth.js` on a recording: it finds the note, predicts a patch, optionally refines it with
CMA-ES, renders the result to `match.wav` and prints how close it is in dB (lower is better).

### Registering your next model

`lab/mine.json` tells the shell what a model is and how to train and use it. Add an entry from the prompt:

```
ort> .register bassline weights=out/bassline.onnx description="next-note model" train+="python3 train/bassline.py {args}" use="qjsm tools/bassline.js {args}"
```

`name=command` makes a step that runs in front, `name+=command` one that runs in the background with a log (training,
dataset building). `{args}` is replaced by what you type after the step name. Then `.train bassline`,
`.use bassline ...`, `.inspect bassline` work like for `synth-params`. An installed shell keeps its registry in
`~/.config/qjs-ort/mine.json`.

### What to build, in the order that pays

The use cases in `AM-DNN-CASES.md`, with status:

| Case | Goal | Status |
|---|---|---|
| 4 | sound to synth parameters | trained, evaluated (2.88 dB against 5.69 for nearest neighbour); needs a listening check and real-note robustness |
| 2 | aubio frames to notes (a tagger over note events) | planned |
| 1 | compose, jam, improvise (GRU over MIDI event tokens) | planned, needs `lab/midi.js` first (section 8) |
| 3 | mix advice | measurements first, a model only where they fail |

Tips: start with the smallest model that could work, always keep a baseline to beat (random, nearest neighbour,
"repeat the last note"), and write the evaluation before the training.

## 10. Choosing a model

Before you download, read the hit with these questions. The shell shows most of the answers.

| Check | Why | Where |
|---|---|---|
| **Size** | small models run fast on a Pi or phone. Under 100 MB is comfortable. | `.files N`, `.set maxMb` |
| **Precision** | `fp32` runs. `fp16` does not (no half-float arrays in JavaScript). `int8`, `q4`, `bnb4` are quantised: smaller, slightly different results, and they need operators your ORT build may lack. | file name; `.set fp32 true` hides the rest |
| **`+data`** | the weights are in a second file, `model.onnx_data`, which must sit next to the `.onnx`. `.download` fetches both. | `.files N` |
| **License** | "other" or non-commercial matters if you share results | the model card (`.describe`, then the page link) |
| **Input** | name, type, shape, and what range and order the numbers must have | `info(m)`, the model card, `preprocessor_config.json` |
| **Labels** | class number to name | `config.json` (`id2label`), loaded for you |
| **Downloads and likes** | a rough sign others got it to run | `.search --sort downloads` |

### The preprocessing cheat sheet

Most "it runs but the answer is nonsense" problems are one of these, in order of frequency:

1. **Scale**: pixels 0 to 255 vs 0 to 1 (`scale: 1/255` does the second).
2. **Mean and std**: after scaling, subtract a mean and divide by a standard deviation per channel. ImageNet models use
   mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`; many others use `0.5` and `0.5`. The model card or
   `preprocessor_config.json` says (`image_mean`, `image_std`, `rescale_factor`).
3. **Channel order**: RGB or BGR (OpenCV is BGR; the helper converts, pass `rgb: false` to keep BGR).
4. **Layout**: `nchw` ([1, 3, H, W]) or `nhwc` ([1, H, W, 3]). The helpers read it from the model's input.
5. **Size**: fixed models need exactly their size; `size: 224` resizes the picture to it. Aspect ratio is not kept.
6. **Sound**: sample rate (usually 16 000), mono, a window of the length the model was trained on.

When unsure, find a picture or sound the model card shows as an example, run it, and compare with the card.

## 11. Speed, threads, other machines

- **Time a model**: `probe(m)` runs it three times and prints the best time. `u2netp` takes about 290 ms for one
  320 x 320 picture on this machine (the same as OpenCV's dnn), and about 2.3 s on a Raspberry Pi 4.
- **Threads and optimisation**: `new Session(file, { intraOpThreads: 4, graphOptimization: 'all' })`. More threads
  speed up one big run; for many small runs (a realtime loop) try `intraOpThreads: 1`.
- **GPU and phone accelerators**: `ort.providers` lists what your ORT build has; today only the CPU provider.
  `new Session(file, { providers: ['cuda', 'cpu'] })` throws when a provider is not in the build (no silent
  fallback). CUDA, XNNPACK and NNAPI are wired but need a different ONNX Runtime build.
- **Raspberry Pi and Termux**: see the README sections on cross-building. The same `.onnx` file and the same
  scripts run there. The lab's picture and sound parts need qjs-opencv, qjs-sound and `xdg-open` (or `$LAB_VIEWER`),
  so on a phone use the plain `Session` API.
- **Realtime**: `session.run` blocks. `session.runAsync` runs the model on a worker thread and gives a Promise.
  Never call back into JavaScript from ORT's threads (the binding does not).

## 12. When something goes wrong

| What you see | Cause and fix |
|---|---|
| `libonnxruntime.so.1 => not found` or `ort` fails to import | an `ort.so` was installed before its library; run `cmake --install` again, or put the build directory first in `QUICKJS_MODULE_PATH` |
| `fetch is not defined`, or a module you installed is "not found" | your `QUICKJS_MODULE_PATH` replaced the defaults; add `/usr/local/lib/quickjs` and `/usr/local/lib/x86_64-linux-gnu/quickjs`, or unset it |
| a script that fetched something never exits | call `process.exit(0)` at the end (qjsm stays alive after a fetch); `ort-shell` does this itself |
| `qjsm` waits on a prompt | you passed `-d`; do not |
| `Cannot use 'reflect' mode to pad dimension with a value of 0` | an empty input: the audio file is shorter than your `--offset`, or the window is empty. The lab moves the window back, but check the file with `.sound` |
| the result is plausible but wrong, or random | preprocessing (section 10): scale, mean and std, channel order, size |
| a size or shape error from `session.run` | print `session.inputs`; a `-1` dimension is free, others must match. `m.fakeInputs({ dims: { input: [1, 3, 224, 224] } })` makes valid inputs |
| an input's `type` is `undefined` | float16 or a non-tensor (sequence, map); choose another file of the model |
| `model.onnx_data` not found | the external weights are not next to the `.onnx`; `.download` fetches both, copying by hand needs both |
| `.search` finds nothing | the Hub's `onnx` filter only covers repositories tagged that way; try other words, drop `--fp32` and `--max-mb`, or use the task of a neighbour idea |
| a black or flat overlay | the mask is constant (`plane` scales min to max); check `stats(r.mask)` |
| a quantised or fp8 model fails to load | the ORT build lacks an operator; use the fp32 file |

If it is none of these: run `probe(m)` on the model alone. If that works, your preprocessing is the problem; if it
fails, the model or the ORT build is.

## 13. Glossary

| Term | Meaning |
|---|---|
| model | a recipe plus trained numbers |
| weights | the trained numbers inside a model |
| ONNX | the file format (`.onnx`) models are exchanged in |
| ONNX Runtime (ORT) | the engine that runs `.onnx` files |
| tensor | a block of numbers with a shape |
| shape, dims | the sizes of each axis, e.g. `[1, 3, 224, 224]` |
| batch | how many examples at once; usually 1 for you |
| NCHW, NHWC | tensor layouts: batch, channels, height, width, or batch, height, width, channels |
| logits | raw output scores before turning them into probabilities |
| softmax | turns logits into probabilities that sum to 1 (one answer among many) |
| sigmoid | squashes each score to 0 to 1 on its own (many answers can be true: tags) |
| classification | one label (or a few) for a whole input |
| segmentation | a label per pixel: a mask |
| mask | a grid of numbers, 0 to 1 or class numbers, the same shape as a picture |
| threshold | the cut level that turns a 0 to 1 mask into inside and outside |
| contour | the outline of a shape, a list of points |
| epsilon | how much an outline may be simplified, in pixels |
| fp32, fp16, int8 | number precision of the weights: 32 bit float, 16 bit float, 8 bit integer |
| quantised | stored with fewer bits: smaller and faster, slightly less exact |
| execution provider | the hardware path (CPU, CUDA, NNAPI) ORT runs on |
| mel spectrogram | a sound turned into a picture of loudness per pitch band over time |
| token | a small integer standing for a word, note event or other symbol |
| autoregressive | generating one token at a time, each from all the ones before |
| `.nnw` | this project's small weights format, read by `nn/nn.js` |
| Hub | huggingface.co, the library of downloadable models |

## 14. Where to go next

Reading, in the order that helps:

| File | What it is |
|---|---|
| [`lab.md`](lab.md) | every shell directive and lab module on one page |
| [`native/ort.md`](native/ort.md) | the `Tensor` and `Session` API, options, errors |
| [`nn.md`](nn.md) | models you train, `.nnw`, the layers |
| [`models/inverse-synth.md`](models/inverse-synth.md) | the Case 4 model: design, spec, workflow, results |
| [`models/graph-blocks.md`](models/graph-blocks.md) | Case 8 step 1: the patch graph grammar, Web Audio and Faust emitters, labsound against Chrome |
| [`AM-DNN-CASES.md`](AM-DNN-CASES.md) | the music and audio use cases in depth, with milestones and risks |
| `../examples/` | the GRU loop, the u2netp cut-out, narration separation and piano transcription |
| `../tests/` | small runnable checks, each a good first read of one feature |
| `../TODO.md` | what is planned next (`lab/` and `nn/` sections) |

Ideas from this guide that are not built yet, as a list you can pick from:

- `lab/midi.js`: write and read MIDI, then a detokenizer for a token model (section 8)
- skeleton thinning for edge maps, so tracing gives centre lines (section 6)
- more task presets: object-detection boxes, depth maps, text embeddings, audio in to audio out
- transcription of instruments other than the piano (section 7)
- one refreshed window for `image.show` instead of a viewer per call

A good first week: run `.source try-ced-tiny`, then segment one of your own pictures and trace it to SVG
(`tasks.vectorize`), then read `tools/match-synth.js` to see a complete model-plus-search tool, then register and
train a small model of your own.
