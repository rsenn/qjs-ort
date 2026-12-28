# TODO

## Status: the proof of concept works (2026-11-24)

`tests/u2netp-poc.js` runs `u2netp.onnx` (the salient-object model of `qjs-opencv/tools/opencv-imgproc.js`) through
`Session`, `Tensor` and `session.run()` and compares the first output with OpenCV `dnn`: max abs difference 7.6e-5,
ORT 290 ms against OpenCV 294 ms for one 320x320 run, 25 runs in a loop give identical results. Run it with the
command in `CLAUDE.md`. The weights stay in `~/Sources/quickjs/qjs-opencv/models/`, never copy them into this repo.

The API is sketched in `doc/native/ort.md`, keep that page in step with the code (entries marked PoC exist).
Done so far, see the ChangeLog: CMake skeleton, `FindONNXRuntime.cmake`, `tools/fetch-onnxruntime.sh`,
`js-utils.[ch]`, the float32 `Tensor`, the minimal `Session`, `session.run()` with output tensors, the PoC script.

## lab/: model search, download and evaluation playground (first version done 2026-11-29)

`lab/` and `doc/lab.md` exist: hf, image, audio, model, tasks, REPL entry. Checked with a downloaded image
classifier (`classify`) and `u2netp` (`segment`, overlay shown). Still open:

- [ ] The REPLs (`qjsm -i lab/lab.js`, `qjsm lab/ort-shell.js`) were only run through scripts or a pipe, not typed into.
- [ ] More presets: object detection boxes, depth maps, text embeddings, audio to audio (wav in, wav out).
- [ ] `trace`: centre lines for edge maps (skeleton before tracing), merging touching paths, SVG `href` as file:// by default.
- [ ] `show()` opens one viewer process per call; a single refreshed window would be nicer.

## Public playground (ONLINE 2026-11-29)

Live at https://ort.transistorisiert.ch/ (nginx, ZeroSSL cert from acme.sh, runit service `ort-playground` as user
`ortplay`) and from https://rsenn.github.io/qjs-ort/play.html. Checked from outside: headless Chrome through both
URLs, the Origin check, upload limits through nginx. `deploy/install.sh status` shows what is in place. Open:

- [ ] The rsenn site config (Playground page and link) is still uncommitted in `rsenn/rsenn`.
- [ ] `deploy/install.sh` (or a check in `status`) should make the OpenCV install directory readable for `ortplay`: a
  reinstall with mode `drwxrw----` took the site down on 2026-11-29 (502 until `chmod o+rx`).
- [ ] Certificate renewal: acme.sh renews by itself; nginx must be reloaded to use the new file (see the sibling hosts).
- [ ] A job runs synchronously in the server's event loop (0.1 to 1.3 s): one visitor delays another. A worker process
  or `session.runAsync` would fix it if traffic grows.
- [ ] The qjsm WebSocket client cannot send a message of 3 MB or more (BUGS).

## GitHub Pages: published 2026-11-29, loose ends

https://rsenn.github.io/qjs-ort/ and the six other qjs-* sites are live with the `family` switcher menu (the
`rsenn/rsenn` changes are uncommitted there). Open:

- [ ] Check `qjs-opencv` and `qjs-modules` for an old `pages.yml` publisher that force-pushes `gh-pages` and would overwrite
  the sync (see the github-pages skill); retire it in the same change.
- [ ] `qjs-modules` lost `docs/api-compatibility-plan.html` and `qjs-lws` `changelog.html` (sources no longer exist);
  `qjs-lws` has a plain-text `ChangeLog` that could become a page.
- [ ] `search: true` for the qjs-ort site once it has more pages (6 now).

## In progress

- [ ] **Case 4 (nn/)**: trained and evaluated; open items in `doc/models/inverse-synth.md` (section 8).
- [ ] **Inverse synth for two organs** (glassloom `keys.js` B3 on offline WebAudio, STK `BeeThree`), on the command line
  and in the browser, IN PLANNING: plan and order in `doc/models/inverse-synth.md` section 10. Order: BeeThree first, then the
  organ; stab protocol; command line before browser; no training until the user says so. Step 1 (spec `off`/`renderer`,
  async render and search) and step 2 (BeeThree spec, renderer, test, dataset smoke run) are done; step 3 (glassloom organ spec, labsound renderer, test) is done; step 4 (ONNX export, ort runner, node test through the shim) is done; step 5 (the browser page) works, the pending tasks are listed below; the two models follow once the user says to train.

## Detour: phalanx TUI performance (2026-12-27, paused)

Not qjs-ort work. Identified and recorded in `~/Sources/phalanx/doc/21_TUI-PERF.md` and its `TODO.md` (P6);
terminal library items in `~/Sources/qjs-modules/TODO.md`. Nothing fixed; the user picks which.

## Dynamic music for paco-paco (use case 10, started 2026-12-22)

Design and rules: `doc/dynamic-music.md`. Decided with the author: layers only, tempo varies, workshop and race first.
Facts about the game came from the `paco-paco` session (no music renderer exists there yet, the game state is not in
code yet, audio is mono 22.05 kHz mixed in JS). Order:

1. Layer engine (`music/`) is done (2026-12-22).
2. [ ] **USER: listen to `out/music-demo.wav`** (`qjsm tools/music-demo.js race|workshop`), say what is off: layer order, fade
   speed, tempo range (0.88 to 1.2 of the file tempo), one-bar reaction time.
3. [ ] **IN PROGRESS: the cue sets**: the author composes the workshop and the race tune as layered Rosegarden files with
   tags (`doc/dynamic-music.md`); until then the skeleton is the stand-in. Open: the race tune's tempo range and how many
   layers.
4. [ ] Cue-set switching (workshop to race, scene changes): bar-quantised crossfade or a bridge clip, key and tempo of the
   two sets must agree or the fade goes through a drum-only layer.
5. [ ] Fix the director state vector with the paco-paco session once game code exists; a logging tool (sliders for the state,
   live play through the ALSA FluidSynth port `fluidr3`, the chosen layer mix is logged) is the training data source.
6. [ ] The net: imitation of the logged rule choices plus perturbed states in PyTorch (`train/`), export `.nnw`
   (`nn/export.py`), inference with `nn/nn.js` (a 2x64 MLP, or a GRU for memory), same `{intensity, bpm}` or per-layer
   gains. Compare against the rule director; keep the rules as fallback.
7. [ ] Hand the runtime (`music/*.js` and `lab/smf.js`) to `paco-paco/src/audio/` once the author agrees; the game provides
   the renderer (its own JS SF2 renderer, TODO.md line 43 there). No design decisions on the paco-paco side from here.
8. [ ] Open question to the author: should the same state sound different on each visit (random layer subsets)?

## nn/: PyTorch-trained models, pure-JS inference (decided 2026-11-26)

Use cases are in `doc/AM-DNN-CASES.md`. Training happens in PyTorch (the audio-ml venv), inference is `nn/nn.js`
(layers, PyTorch parameter layout) reading `.nnw` files written by `nn/export.py`; ORT stays the cross-check
for models that can be exported to ONNX. Done: format, Linear, Embedding, LayerNorm, Conv1d, GRU/LSTM
(multi-layer, bidirectional, carried state), activations, softmax, sampling; numpy-reference test
`tests/nn-test.js`. Next, in this order:

1. [ ] **Use case 4 (synth parameters from audio), trained and evaluated**: design, results and the open items (listening check,
   augmentation and a wider training range, a second synth) are in
   `doc/models/inverse-synth.md`.
2. [ ] Check the layers against real torch output once (`export.py` + `torch.nn.GRU` in the venv, torch is not
   installed in the system python), add the result to the fixtures.
3. [ ] **Use case 2 (aubio frames to notes)**: BiGRU tagger, JS side feeds aubio output.
4. [ ] **Use case 1 (compose/jam)**: GRU over MIDI event tokens, `sample()` for generation.
5. [ ] **Use case 3 (mix advice)**: DSP metrics first, a model only where metrics fail.
   **Use case 5 (vector graphics, icons and glyphs as SVG paths)**: plan in `doc/AM-DNN-CASES.md`; starts with the
   dataset builder from fonts, `tools/svg-render.js`, then the 5b vectorizer; inference on `ort.so` (KV-cache export).
   **Use case 6 (schematic image to netlist)**: plan in `doc/AM-DNN-CASES.md`; starts with `tools/render-eagle.js`
   (the author's ~295 EAGLE `.sch` files give exact labels) and the connectivity/ERC code on ground-truth inputs.
   Target images are book scans and photos (decided 2026-11-26): corpus survey and the review page come first, then
   the degradation pipeline; real labelled figures decide the result.
   **Use case 7 (composite instruments bred by a GA, controlled through a DNN)**: idea only, written up in
   `doc/AM-DNN-CASES.md` (Case 7). First steps when taken up: a doc page for the labsound binding in
   `../qjs-sound/doc/native/` (none exists), the neutral patch-graph JSON and catalogue (sndobj backend first), then a
   parameter-only GA against the Case 4 log-mel metric.
   **Use case 8 (sound to building blocks, a model that proposes the patch)**: written up in `doc/AM-DNN-CASES.md` (Case 8),
   step 1 (grammar, interpreters) built and committed 2026-12-04 (8423b2c), see `doc/models/graph-blocks.md`. Next, in order:
   1. Faust: no compiler here, the emitted source (`nn/graph/faust.js`) is unchecked. Get one (the wasm of
      `@psalomo/wasm-music-faust` that `~/Sources/javascriptmusic` uses, a download, or a faust install: the user decides),
      compile the random graphs and compare their audio with Web Audio, block by block, the way `tools/engine-blocks.mjs` does.
      Expect differences only where `approximations` says so (non-sine waves, noise stream, shaper oversampling).
   2. Dataset generator for random graphs (`tools/render-dataset.js` style, a graph mode: seed, count, `maxNodes`, `.nnw` with
      features, tokens from `encode()` and midi), rendered on qjsm with labsound; a determinism check like
      `tests/stkpatch-determinism-test.js`; a size and speed measurement (renders per second at 6 nodes).
   3. Stage 1: the synth chooser over the existing synths (glassloom organ, BeeThree, the STK patch) with the Case 4 regressor
      behind it; needs the training of the organ and BeeThree models first (item "Training" of the inverse synth list).
   4. Stage 2: the graph decoder, a small transformer over the tokens of `graph.js` conditioned on the log-mel; training loss
      first cross-entropy, then the audio distance (a differentiable renderer or reinforcement on the search score); the export
      to `.nnw`/ONNX and the decoder loop in JS (`nn/nn.js` has no attention layer yet, check `nn/models/`).
   5. Stage 3: refine a guess by CMA-ES on the structure and parameters (reuse `nn/synths/refine.js` and the GA of Case 7).
   6. Decide the block set for stage 2 (more blocks? a Karplus-Strong or modal block for plucked sounds, a noise colour, a
      pitch envelope, a parallel mix with weights) and the node cap; widen only after stage 2 works on the small grammar.
   7. Small loose ends: `tests/graph-test.js` runs on qjsm only (a node and a browser run of the pure parts, `blocks.js`,
      `graph.js`, `faust.js`, would show portability); `graph-compare.mjs` is a tool, not a test (a short run of 10 graphs
      with a 1 dB limit would catch a labsound regression); labsound agrees with Chrome to 0.04 dB mean on 250 random graphs
      (rerun `node tools/graph-compare.mjs 100 2` when labsound is rebuilt, remaining differences are filter peaks 3 to 7%
      apart, cause not found); Chrome's resonant biquad blows up with audio-rate cutoff modulation (kept out by the grammar,
      a note for any later block with audio-rate parameter modulation).
   **Use case 9 (one model for accompaniment, answers and inpainting on multi-channel MIDI)**: idea only, written up in
   `doc/AM-DNN-CASES.md` (Case 9). Ordered:
   1. **Musical analysis, ours, can start now** on the shared SMF module (`lab/smf.js`, a verbatim copy of `qjs-sound/lib/smf.js`: never
      edit the copy, `diff ../qjs-sound/lib/smf.js lab/smf.js` shows drift; `parse`, `channelView`, `songInfo`, `notes`, `timeline`;
      the Song has no track name field, names are meta 0x03 events, `songInfo(song).names`; `ppq` is undefined under SMPTE; bar length in
      ticks = ppq * num * 4 / den, 4/4 without a time signature; `notes` of a track come in the order they end): a bar and beat grid, key,
      chords, a role per channel (melody, bass, chords, drums; channel 10 is drums, otherwise program and note statistics),
      polyphony, range and density. Not SMF code. It feeds the inventory script and the tokeniser; a module under `nn/` or `lab/`.
   2. An inventory script over the author's MIDI files (files, bars, channels, programs, roles, polyphony, tempo, how many files
      have a usable melody plus accompaniment split).
   3. The tokeniser with channels and a lossless round trip (shared with use case 1), the task sampler, then a small model on
      accompaniment. Read the Multi-Track Music Machine and Anticipatory Music Transformer papers before fixing the format.
   Needs from the author: how many files, which genre, a GPU or not. (`lab/midi-model.js` `readMidi`/`writeMidi` and `lab/demos/common.js`
   `writeMidi` use the shared module since 2026-12-05; `readMidi` still throws on SMPTE timing.)
6. [ ] Perf: this qjsm runs about 7M simple loop iterations/s (2026-11-26), so a 400k-MAC layer costs ~60 ms; measure a 2-layer GRU(256) step; if too slow, an optional native `matvec` helper.

## How to work on C tasks here

Read first: `CLAUDE.md` of this project, `doc/native/ort.md`, the `quickjs-native-bindings` skill (sections 3, 4, 7,
16, 17, 19, 23), `comment-style` (context `C | quickjs | ...`). Everything goes into `quickjs-ort.c` for now (one
file; split into `ort-*.c` only when it passes about 800 lines, and then ask). Build and run exactly as in
`CLAUDE.md` (`cmake --build build/x86_64-linux-debug`, `QUICKJS_MODULE_PATH=build/x86_64-linux-debug qjsm tests/x.js`). `qjsm -e` cannot `import`, write
a script file. Check the build output for warnings; there must be none.

Facts verified against this tree, so you do not have to rediscover them:

- ONNX Runtime headers: `third_party/onnxruntime-linux-x64-1.32.0/include/onnxruntime_c_api.h`
  (`ORT_API_VERSION` is 32). Every call goes through a `const OrtApi*` table, `ort->CreateEnv(...)`, there are
  no free functions. Get it once with `OrtGetApiBase()->GetApi(ORT_API_VERSION)`; it is NULL when the loaded
  library is older than the header, throw `Error` then.
- Almost every `OrtApi` function returns an `OrtStatus*`: NULL is success, else it must be released with
  `ort->ReleaseStatus(status)` after reading `ort->GetErrorMessage(status)` and `ort->GetErrorCode(status)`.
  Never ignore a returned status; that is how bad input becomes a crash later.
- `OrtValue`, `OrtSession`, `OrtEnv`, `OrtMemoryInfo`, `OrtSessionOptions`, `OrtTensorTypeAndShapeInfo` are freed
  with `ort->ReleaseValue`, `ReleaseSession`, ... (all tolerate NULL).
- Strings from `SessionGetInputName`/`SessionGetOutputName` are allocated with the allocator passed in; use
  `ort->GetAllocatorWithDefaultOptions(&alloc)` (do not release it, it is a process singleton) and free each name
  with `alloc->Free(alloc, name)` after copying it.
- Helpers live in `js-utils.[ch]`, read `js-utils.h` first, every function has its contract there. They are
  tested, do not reimplement them: `js_class_register` (class, prototype, constructor in one call),
  `js_object_from_target` (the constructor tail), `js_typedarray_kind`/`js_typedarray_get`/`js_typedarray_expect`
  (exact typed array kind, bytes without copy, offset applied), `js_typedarray_external` (view over native memory
  with a free callback), `js_typedarray_copy`, `js_array_toint64` (dims), `js_array_length`, `js_global_get_str`.
  Kinds are the `JSTypedArrayEnum` of `quickjs.h`. qjs-modules `utils.h` is not installed, so it is not used.
- QuickJS facts, tested; `js-utils.c` already handles them, they explain why it looks as it does:
  `JS_NewArrayBuffer` does not call its free function when it fails, `js_typedarray_external` calls it exactly
  once in every case; `JS_NewTypedArray(ctx, 1, &buf, kind)` gives a **length 0** array for an ArrayBuffer, the
  view needs `(buf, 0, count)`; `JS_GetTypedArrayBuffer` rejects a `DataView` here; the class id of a typed array
  gives its exact kind (an `Int16Array` is not a `Uint16Array`), the `constructor.name` trick of qjs-sound does not.
- Pointer rules from the skill: `JS_GetOpaque2` in every method, `JS_GetOpaque` only in finalizers; finalizers get a
  `JSRuntime*`, so free with `js_free_rt`, `JS_FreeValueRT`; read `argv[i]` only after checking `argc > i`; a
  `JSValue` kept in a native struct needs `JS_DupValue` and a `gc_mark` that calls `JS_MarkValue` on it.
- Code style: no braces around one-statement bodies, declarations initialised where the value is known, group
  declarations as the skill says; `JSValueConst argv[]` in signatures; names `js_ort_<class>_<what>`, class ids
  `js_ort_tensor_class_id`, `js_ort_session_class_id`; comments per `comment-style` (print the ruleset with
  `comment-style/scripts/rules-for 'C | quickjs | js-facing'` and `'... | prototype'`).
- Every task ends with: ChangeLog entry (format in `CLAUDE.md`), this TODO item deleted, `doc/native/ort.md`
  adjusted if the behaviour differs from the sketch, bad-input cases tried by hand (a crash shows up as a silent
  exit 139), and a leak check as in skill section 16 (run with N and 25*N rounds under `qjsm -d`, diff the dumps).
  Do not commit unless asked.

## Next, in this order

- [ ] **Check on the real targets**: Windows wide path (`js_ort_session_from_file` compiles with mingw, never run),
  the Android library and `nnapi` on a phone (use the `remote-targets` skill), CUDA with a CUDA build of ONNX
  Runtime on the workstation (the RTX 2070), XNNPACK on the Pi.
- [ ] **Float16 tensors** (still postponed): no typed array in this QuickJS, so `Uint16Array` bits or a helper; decide first.
- [ ] **opencv-imgproc.js**: an `ort` backend for `--dnn-model` next to `dnn` (qjs-opencv's file, ask first).
- [ ] `runAsync()` through a worker thread and a promise (no JS calls from ORT threads).
- [ ] `IoBinding` for reusing output buffers in a realtime loop (audio blocks).
- [ ] Register in the stacks: js-engines `PROJ_ort` in menuconfig (`Config.qjs-projects.in`, `configs/*_defconfig`,
  `tools/kconfig/check-options.sh`, requested from that session), through the N-API adapter on Bun/Deno
  (`qjs-api-wrap/napi-qjs-wrap.cpp`; the other adapters are `sm-`, `v8-`, `jsc-qjs-wrap.cpp` there). The quickjs
  repository wiring (`ORT:OFF` in `add_quickjs_modules_subdirs()`, `.gitmodules`) is done but uncommitted there.
- [ ] Cross build for Termux (the Termux ORT package). The Raspberry Pi build works, see `tools/aarch64-clang.toolchain.cmake`.

- [ ] **Inverse synth, pending tasks (recorded 2026-12-04; details in `doc/models/inverse-synth.md` 8, 10.9 to 10.11)**

  Organ engine (decided 2026-12-04: the dataset comes from Chrome, `tools/render-dataset-browser.mjs`, 10.10):
  1. Labsound now renders the organ like Chrome (0.16 dB mean log-mel on 30 patches, 44.5 dB before, `doc/models/inverse-synth.md`
     10.11), so `tools/eval-synth.js` and `tools/match-synth.js` can keep rendering it on labsound. Left: decide which
     engine makes the organ dataset (Chrome, `tools/render-dataset-browser.mjs`, or qjsm `tools/render-dataset.js`; the
     features are the same to 0.5 dB), and check `tools/eval-synth.js` on the organ once with both.
  2. Re-run `node tools/engine-blocks.mjs` and the 30-patch comparison when labsound is rebuilt. Known residuals: a sawtooth
     through band-pass and low-pass has a 4% lower peak than Chrome (bands within 0.8 dB), biquad and ConstantSource still read
     smoothed params in labsound (the organ is unaffected, qjs-sound knows).
  3. Training (only when the user says so): the glassloom-organ model on a Chrome dataset (50 000 examples take about
     25 minutes), the BeeThree model on a `tools/render-dataset.js` dataset on qjsm. Then eval, match, and the page with the
     organ model (`web/inverse-synth.json` lists no organ model yet).

  Browser page (`web/inverse-synth.html`):
  4. Try the file input and the Save button by hand in a real browser window (only the functions were called in headless Chrome).
  5. Compare native and browser searches on equal targets: feed the native render's samples to the page.
  6. The page is not committed to a place yet: `web/` pages and the playground (`doc/playground.md`) could link to it.

  Case 4 model quality (`doc/models/inverse-synth.md` 8):
  7. A listening check (A/B) of 20 held-out synthetic targets and the cello matches; an out-of-domain check with a target from
     a different patch family.
  8. Augmentation and a wider training range; more data (100k to 500k examples) if the model is data-limited.
  9. A multi-resolution STFT/MFCC distance; the nearest-neighbour baseline over all examples.
  10. `--refine` on the playground server (Match runs the model's guess only).
  11. A second synth or effect, then effect chains; Case 7 of `doc/AM-DNN-CASES.md` builds on this.

  Later, small:
  - A refine step in a worker so the page does not block.
  - `stkpatch.js` could use `StkFrames` blocks again (qjs-sound fixed the slowdown, per-sample ticking works on both builds).
  - Record the glassloom commit in `nn/synths/glassloom-organ.json` again when the organ voice changes (now ea0bbea).
  - Not committed in other repos, rebuild to get them: qjs-sound `FmX` setters, the wasm heap and `StkFrames` fixes
    (qjs-sound-2, js-engines `qjs-api-wrap`).

## Browser: `onnxruntime-web` + pure JS shim (decided 2026-12-03)

Decision of the user, relayed by the js-engines session that built the Emscripten flavour of `qjs-api-wrap`:
in the browser qjs-ort uses the `onnxruntime-web` runtime and a pure JS shim that adapts it to the qjs-ort
JS-facing API (`InferenceSession`/`Session`, `Tensor`, ...). It does NOT compile the C binding through js-engines'
`emscripten-qjs-wrap.cpp` and does not link ORT's wasm into a QuickJS module.

- Goal: one script runs on native qjsm (C binding) and in the browser (shim) against one API.
- The shim is a plain ES module: typed arrays in and out, no QuickJS C API layer.
- [ ] Done 2026-12-03: `web/ort-web.mjs`, see `doc/web.md`. Left to do:
  - Use it in the playground: a page that runs a model in the browser (the models in `nn/` and the curated ones).
  - Not covered by the shim yet: `float16` and `bfloat16` (native has them since 2026-12-16), `IoBinding`, `runAsync`.

## midi-model (`lab/midi-model.js`, see `doc/midi-model.md`)

- [ ] Live jam: notes from `portmidi` -> `notesToRows` -> `model.generate` -> play the answer (not tried; about 10
  events per second should do for call and response).
- [ ] Layering: `.compose --from` on its own output, one part at a time (not tried).

## Playground: music models (done 2026-11-29, see doc/playground.md)

- The public instance offers compose and match (2026-11-29, `deploy/install.sh music`). Not yet watched: several
  visitors composing at once (one job is about 10 s and 900 MB resident, the 3 GB data limit is per process).
- [ ] Find a Hub music tagger to curate for `tag` (`.search --music --task audio-classification --fp32 --max-mb 100`,
  check `kindsOf` accepts it); none is curated yet beyond the CED taggers.
- [ ] Match has no search around the model's guess on the server (a `--refine` run blocks the loop for seconds); it
  could run as a stepped generator like compose.
- [ ] Own ONNX models: the config entry `"weights"` is supported but untested with a real own `.onnx`.

## Narration separation and piano transcription (examples, lab/separate.js, lab/transcribe.js)

- [ ] CMake installs `lab/` and the exporters but not the two examples.
- [ ] Each of the four htdemucs graphs carries its own copy of the STFT basis; 293 MB per source.
- [ ] Not tried on the Pi or the phone; separating 55 s on the CPU peaked at 5.3 GB (`--shifts 0`).
