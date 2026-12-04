# Inverse synth: audio in, synth parameters out

Design, specification and implementation of the model that listens to a sound and predicts the parameters of one
fixed synth patch, so that rendering them sounds like the target. It is "Case 4" in
[`../AM-DNN-CASES.md`](../AM-DNN-CASES.md), where the other use cases are.

**Status (2026-12-04):** built, trained and evaluated on synthetic notes; tried on five real cello plucks. Not done:
a listening check, audio augmentation, a wider training range, a second synth.

## 1. Goal and approach

Given a clip of one note, find parameters of a given patch that render something close to it. First target: one
subtractive STK patch (18 parameters), because it renders offline from qjsm and the data is free: render the patch
with random parameters, the parameters are the exact label.

- **4a, direct regression (the inverse model).** Log-mel features of the target -> parameter vector in one forward
  pass. Pure JS inference, no native code.
- **4b, refinement by search.** The guess of 4a starts a derivative-free search (separable CMA-ES): render, compare
  features with the target, adjust. It repairs the guess where parameters are ambiguous or the target lies outside
  the training distribution. The feature distance is the loss, so the synth need not be differentiable.
- Out of scope: a differentiable synth (DDSP style). Revisit only if 4b is too slow.

Pipeline:

```
random labels --render--> audio --logMel--> features   (dataset, labels are exact)
features + midi --PyTorch--> model.nnw                  (train/synth-params.py)
target.wav --cut, aubio pitch, logMel--> model --> labels --render--> match.wav
                                           \--> CMA-ES around the guess (4b), distance = log-mel L1
```

## 2. Specification

### 2.1 The synth spec, `nn/synths/stkpatch.json`

One JSON per synth: `name`, `description`, `sampleRate`, `protocol` and `params`. The spec travels in the `.nnw`
meta, so the JS side needs nothing else to denormalise and apply a prediction.

| Field | Meaning |
|---|---|
| `protocol` | the fixed render: `duration` 1.2 s, `gate` 0.6 s, `velocity` 1.0, `midiMin` 36, `midiMax` 84; one note, 22.05 kHz |
| param `type` | `float` (`min`, `max`, `scale` `linear` or `log`, optional `unit`) or `choice` (`choices`) |

The 18 parameters, in label order:

| Group | Parameters |
|---|---|
| oscillators | `wave` (saw to square, 0..1), `osc2Level` (0..1), `osc2Detune` (0..40 cents), `subLevel` (0..1, sine an octave down), `noiseLevel` (0..0.4) |
| filter | `filterType` (choice: lowpass, bandpass, highpass), `cutoff` (80..8000 Hz, log), `resonance` (0.5..10 Q, log), `envAmount` (0..4 octaves), `envDecay` (0.02..1 s, log) |
| amplitude | `attack` (0.002..0.4 s, log), `decay` (0.02..1 s, log), `sustain` (0..1), `release` (0.02..0.6 s, log) |
| effects | `echoTime` (0.05..0.4 s), `echoMix` (0..0.5), `reverbTime` (0.2..3 s, log), `reverbMix` (0..0.5) |

There is no LFO.

### 2.2 Labels

A label vector has one slot per parameter, in spec order (`nn/synths/params.js`): a float holds the normalised value
0..1 (log scale where the spec says so), a choice holds the class index. `denormalize(spec, labels)` gives real
units, `normalize(spec, values)` goes back.

Switch-like parameters are sampled as an exact zero a share of the time, so the model learns "absent". The shares
are in `sampleLabels`: `osc2Level` 0.3, `subLevel` 0.4, `noiseLevel` 0.5, `echoMix` 0.5, `reverbMix` 0.5, `envAmount`
0.15. The renderer skips a module whose level is 0, and the search can land on an exact zero because it clamps to the
box.

### 2.3 Features, `nn/features.js`

Log-mel spectrogram: 48 mels, 1024-point FFT, hop 512, 22.05 kHz, fMin 30, fMax 10000, floor -80 dB. 1.2 s gives 50
frames, so the input is 50 x 48. Levels are **absolute**, not normalised per clip, and the MIDI pitch is a separate
input. The code is pure JS and is the one definition for the training dump and for inference: never port it to
Python. The config goes into the `.nnw` meta.

Not built: a global feature vector (MFCC means, centroid, flatness, attack time). The time-flattened conv output
already carries the envelope.

### 2.4 Model, `nn/models/synth-params.js` and `train/synth-params.py`

```
mel [50, 48] normalised per mel bin
  Conv1d 48 -> 64, k5, stride 1, ReLU
  Conv1d 64 -> 96, k5, stride 2, ReLU
  Conv1d 96 -> 64, k5, stride 2, ReLU
  flatten in time order, append (midi - 60) / 24
  Linear 256, ReLU; Linear 256, ReLU
  head: 17 sigmoid floats + 3 logits for filterType
```

360 k parameters, about 2.3 M multiply-adds. The conv output is flattened in time order, not pooled: pooling would
lose the envelope. Layer names (`conv1..3`, `fc1`, `fc2`, `head`, `norm.mean`, `norm.std`) match the PyTorch module,
and the `.nnw` meta holds `synth`, `spec`, `features`, `pitch` (`center` 60, `scale` 24), `frames`, `floats`,
`choices`, `choiceSizes` and `valLoss`.

Training: Adam, learning rate 2e-3 with one cycle, batch 256, 60 epochs, Gaussian noise 0.05 on the normalised input,
the checkpoint with the best validation loss kept. Loss: mean L1 of the sigmoid floats plus 0.3 times the
cross-entropy of the choice. Rendering inside the training loop is too slow, so the audio-feature distance is used
only for evaluation and for 4b. The trainer also writes `<out>.check.nnw`, a few validation inputs with its own
outputs, which `tests/synth-params-test.js` compares with the JS inference.

### 2.5 Dataset, `tools/render-dataset.js`

Each example draws its labels from `sampleLabels` and a MIDI note uniformly in `midiMin..midiMax`, renders the patch
and stores `features [N, T, nMels]`, `labels [N, P]` and `midi [N]`, not the audio. Example `i` of a shard uses the
seed `seed * 1000003 + i`, so one shard can be regenerated alone. Made: 8 x 6000 train, 2000 validation, 300 test, in
`data/synth/` (git-ignored). A render takes about 0.1 s and the features about 0.3 s, so ten processes on eight cores
give about 1.3 examples per second each.

### 2.6 Refinement, `nn/synths/refine.js`

`refine({ spec, start, evaluate, evals, seed, sigma })`. The float parameters are searched with a separable CMA-ES
(diagonal covariance, Ros and Hansen 2008) in the normalised space, clamped to the box. Each choice is tried at every
value first with the floats of `start`; the best value stays fixed during the search and the others are tried again
at the end with the refined floats. Pure JS: the renderer comes in through `evaluate`. A render plus its features
costs about 0.4 s, so `--refine 480` is about 3 minutes.

### 2.7 Matching a recording, `nn/synths/match.js`

`cutNote` cuts at the first sound (1 % of the peak, 5 ms before) and trims or pads to the protocol length.
`detectMidi` takes the median of the confident aubio `yinfft` frames inside the gate. `matchNote(model, note, midi,
{ refine })` predicts, optionally refines, renders and returns `{ labels, values, audio, distance, guess }`. The
distance is the mean absolute log-mel difference in dB.

## 3. Files

| Path | Role |
|---|---|
| `nn/synths/stkpatch.js`, `stkpatch.json` | the patch, `render(values, midi, spec)`, and its spec; qjsm only (needs `stk`) |
| `nn/synths/params.js` | `denormalize`, `normalize`, seeded `rng`, `sampleLabels` |
| `nn/features.js` | log-mel front end |
| `tools/render-dataset.js` | dataset shards |
| `train/synth-params.py` | trainer |
| `nn/models/synth-params.js` | `SynthParams.load(buffer).predict(mel, midi)` |
| `nn/synths/refine.js` | 4b search |
| `nn/synths/match.js` | cut, pitch, predict, refine, render, distance |
| `tools/match-synth.js` | command line over `match.js` |
| `tools/eval-synth.js` | baseline comparison on the test shard |
| `out/synth-params.nnw` | the trained model, 1.4 MB (git-ignored) |
| `tests/nn-features-test.js`, `tests/synth-params-test.js`, `tests/refine-test.js` | mel front end and label roundtrip; JS against PyTorch; the search on toy targets |

The playground's **Match** task uses `match.js` and the model; `lab/demos/case4-synth.js` and `lab/mine.json` (the
shell) also use the trained model.

## 4. Workflow

```sh
export QUICKJS_MODULE_PATH=/usr/local/lib/x86_64-linux-gnu/quickjs
for s in 1 2 3 4 5 6 7 8; do qjsm tools/render-dataset.js data/synth/train-$s.nnw 6000 $s & done
qjsm tools/render-dataset.js data/synth/val.nnw 2000 100
qjsm tools/render-dataset.js data/synth/test.nnw 300 101
~/.venvs/audio-ml/bin/python train/synth-params.py data/synth out/synth-params.nnw --epochs 60
qjsm tests/synth-params-test.js out/synth-params.nnw
qjsm tools/eval-synth.js out/synth-params.nnw data/synth/test.nnw 300     # about 15 min
qjsm tools/match-synth.js take.wav --out match.wav --json params.json [--midi N] [--refine 480]
```

`match-synth.js` options: `--midi N` (default: aubio), `--out FILE` (default `match.wav`), `--json FILE`, `--gain DB`
or `--peak DB` (scale the target so its peak is DB dBFS; training peaks run from -28 to +1 dBFS, median -9, so
`--peak -9`), `--refine N` renders of search, `--random N` (print the distances of N random patches), `--diff` (mean
level difference in dB per time quarter and band quarter), `--model FILE`. Levels are absolute in the features and
loudness depends on the parameters, so a recording at another level matches worse. The venv `~/.venvs/audio-ml` has
PyTorch with CUDA and numpy.

## 5. Results

Training (60 epochs, flat after epoch 50): validation loss 0.1256, parameter L1 0.1208. Worst parameters `osc2Detune`
(0.244), `osc2Level` (0.228), `wave` (0.185); best `cutoff` (0.040), `reverbMix` (0.042), `release` (0.049).

Log-mel L1 distance in dB on the 300 test notes (`tools/eval-synth.js`):

| | mean | median |
|---|---|---|
| truth (the patch is deterministic) | 0.000 | 0.000 |
| model | 2.880 | 2.618 |
| nearest neighbour | 5.689 | 5.620 |
| random parameters | 21.654 | 21.300 |

The nearest neighbour searches one 6000-example shard on every 4th frame, so it is a weak baseline; a search over all
48 000 examples is not done. The metric is the single-resolution log-mel distance, not yet a multi-resolution
STFT/MFCC one.

Real recordings, LabSound's `cello_pluck_*.wav` (44.1 kHz stereo, notes 49 to 69, 2026-11-28; the file names are an
octave below the pitch aubio reads). The model alone: 3.9 to 5.9 dB for the three higher notes (the median of 60
random patches is 25 to 27 dB, the best about 8.5), but 9.9 and 11.0 dB for the two lowest, worse than the best random
patch; the rendering is 12 to 20 dB too loud in the middle bands all along the note. With `--refine 480` (473 renders)
the notes 69, 64, 59, 54 and 49 reach 2.92, 2.92, 2.42, 4.22 and 4.66 dB (from 4.45, 5.96, 3.89, 9.91, 11.04). So the
patch can get close to a plucked cello, and the weak part is the model's guess outside its training distribution.

## 6. Quirks

- `stk` reverbs: `FreeVerb` renders differently on every call (uninitialised state), and `JCRev.tick(frames)` on a
  mono `StkFrames` gives garbage (NaN, hundreds of dB). The patch ticks `JCRev` per sample (it returns `[left,
  right]`, folded to mono) and `render()` throws on a non-finite sample. Both are qjs-sound matters, not fixed here.
  This bug corrupted the first dataset. `tests/stkpatch-determinism-test.js` guards against this kind of leak: 40 patches
  render bit-identically twice with another patch in between, cover every filter type and every effect on and off, and the
  fingerprints of 8 patches from two separate processes are equal.
- A patch that blows up is a bad candidate, not an error: `matchNote` scores it 1000 in the search.
- `qjsm`'s `os.seek(fd, 0, os.SEEK_END)` returned 0 here; the tests read files with `std.open`, `seek`, `tell`.
- Pure-JS inference of the model took 1.7 s while the machine was busy rendering, about 2 s on the playground's first
  call. `ort.so` would make it milliseconds.

## 7. Risks

- **Parameter ambiguity** (several settings sound the same): regression averages them into a wrong middle. Mitigated
  by 4b; a mixture-density output or a few candidates would be the model-side fix.
- **Synthetic-to-real gap**: the cello test shows it. Open: audio augmentation (level, short reverb, noise on the
  target side), a darker or wider training range, real samples early in the evaluation.
- **Non-determinism of the synth**: seeds, no wall-clock in the patch. A determinism test for `stkpatch` is still to
  write.

## 8. Open work

The numbered list with all pending tasks is in `TODO.md` (Inverse synth, pending tasks). In short:

- **Organ engine**: labsound now matches Chrome (10.11); choose the engine for the organ dataset and check `tools/eval-synth.js`
  on the organ.
- **Training** of the glassloom-organ model (Chrome dataset) and the BeeThree model (qjsm dataset), when the user says so;
  eval, match and the page with those models.
- **Browser page**: the file input and the Save button by hand; native and browser searches on equal targets.
- **Case 4 model quality**: a listening check (A/B) of 20 held-out synthetic targets and the cello matches; an
  out-of-domain check with a target from a different patch family; augmentation and a wider training range; more data
  (100k to 500k examples) if the model is data-limited; a multi-resolution STFT/MFCC distance; the nearest-neighbour baseline
  over all examples. (The determinism test of `stkpatch` is done: `tests/stkpatch-determinism-test.js`, 2026-12-04.)
- `--refine` on the playground server (Match runs the model's guess only).
- A second synth or effect, then effect chains; Case 7 of the use-case document (a GA-bred instrument controlled
  through a DNN) builds on this.

## 9. Adding a second synth

1. Write `nn/synths/<name>.json` (parameters, ranges, scales, choices, protocol, `renderer`, `off`) and a renderer
   module `render(values, midi, spec)` that is deterministic and throws on a non-finite sample. It may return a
   Promise. `renderer` is its path relative to `nn/synths/` (`loadRenderer` in `synth.js`; a spec without the field
   gets `stkpatch.js`).
2. `off` is the table `{ name: share }` of switch-like parameters sampled as an exact zero, `{}` for none (a spec
   without `off`, such as the model stored before it existed, gets the `stkpatch` table).
3. `render-dataset.js` takes the spec as its fourth argument; `train/synth-params.py` reads the head layout from the
   spec, and `SynthParams` reads it from the meta. The network input (50 x 48 mel, pitch) fits any one-note protocol;
   a phrase or a different length changes `frames` and the flatten size.
4. Copy `tests/stkpatch-test.js` for the synth (determinism, protocol length, finite and not silent). Render a
   dataset, train, run `eval-synth.js` against the nearest-neighbour and random baselines.

A sample-based or hardware source (a General MIDI or MT-32 sound, say) has no parameters to render offline from
qjsm; a patch family has to be written for it first. That decision is open.

## 10. Two organs, command line and browser (decided 2026-12-04)

Targets: the B3 organ of glassloom (`~/Sources/glassloom/app/synth/keys.js`, `organ()`, a WebAudio graph) and STK's
`BeeThree` (4-operator FM, TX81Z algorithm 8, `third_party/stk/src/BeeThree.cpp`). One model per synth, each with its
own spec, dataset and `.nnw`; a target can be matched against both and the closer one kept. The model runs on the
command line (qjs-sound-lab, qjsm) and in the browser.

Decisions:
- **Organ A is rendered by the real WebAudio graph**, offline: labsound's `OfflineAudioContext` on qjsm, the browser's
  own in a page. No second copy of the DSP, so the model matches what the app plays. Checked 2026-12-04: `makeVoice(ctx,
  'organ').play(71, 0, 0.6, 1, false)` on a 22.05 kHz offline context renders 1.2 s in qjsm, and two renders are
  sample-identical. (Its peak is 2.1: the voice's level and drive exceed 1, which is fine for a log-mel target.)
- **Organ B renders with the `stk` binding** on qjsm and with the wasm build of STK in the browser.
- **Inference** goes through ONNX Runtime in both places: `ort.so` on the command line, onnxruntime-web through
  `web/ort-web.mjs` in the browser. The trainer exports ONNX next to the `.nnw`.

Parameters:
- A, what the voice has: level, drive, Leslie speed (depth follows), brightness (the upper drawbars), smear (on or
  off). That is five; the drawbar levels, the click, the wah and the tone filter are constants in `keys.js`. A richer
  space needs glassloom to expose them as voice options.
- B, what `FM` exposes: the four operator gains, `setControl1/2` (operator 4 feedback, operator 3), vibrato speed and
  depth. The ratios (0.999, 1.997, 3.006, 6.009) and the ADSR times are fixed in the constructor.

What changes in the code (the hard-wired parts of section 9):
1. **Done 2026-12-04:** the spec names its renderer and carries the switch-like shares (`synth.js` `loadRenderer`,
   `spec.off`); `render-dataset.js`, `eval-synth.js` and `match-synth.js` load the renderer from the spec. The dataset
   of `stkpatch` is byte-identical to the one before the change (tensors compared on 12 examples).
2. **Done 2026-12-04: rendering may be async.** `OfflineAudioContext.startRendering()` is a Promise, so `render()`
   returns a Promise for organ A. `refine.js` is one generator-based search with two drivers, `refine` (sync evaluate)
   and `refineAsync`; `match.js` has `matchNoteAsync` next to the synchronous `matchNote`. The same seed gives the
   same result through both (`tests/refine-test.js`).
3. A host for glassloom's voice code on qjsm: `keys.js` imports `core/device.js` (`phone()`), `music/chords.js` and
   `strings-node.js` (a worklet node, only the piano uses it). The adapter must stub or vendor them; the organ path
   needs only the first two.
4. ONNX export in `train/synth-params.py`, and a runner that picks `ort` (native or web) over `nn/nn.js`.
5. A browser page: load the model, decode a dropped file, predict, refine in a worker, play the rendering.

### 10.1 Amendments from glassloom (2026-12-04)

1. **Order: BeeThree first**, the glassloom organ second. STK renders in qjsm today, so BeeThree needs only a spec.
2. **Stab protocol.** What the user likes is the organ on short notes (stabs of about 0.1 to 0.2 s), not 1.2 s notes
   with a 0.6 s gate. Both new specs use a stab protocol: gate about 0.15 s, total 0.6 to 0.8 s with a tail. The mel
   input shrinks (0.7 s is about 30 frames) and so does the flatten size; the trainer reads both from the data, the
   JS model from the meta. Decided before any dataset is rendered.
3. **Parameter surfaces.** BeeThree: the spec has to make the fixed values parameters, which means a renderer that
   builds the instrument and sets them: the four operator gains, the four ratios as small offsets (they may explain the
   "slight dissonance" the user hears; unproven), operator 4 feedback (`twozero`), operator 3 and 4 ADSR times and
   sustain, vibrato depth. The glassloom organ: glassloom adds an optional params object to `keys.js` (proposed: five
   drawbar levels, a ratio offset in cents per drawbar, click level and decay, attack, release, Leslie vibrato depth);
   the spec follows that surface. Ownership: qjs-ort owns specs, adapters, datasets and training; glassloom owns
   `keys.js` and never has it edited from here.
4. **The command line comes first**; the browser is a later, optional step. The inverse synth is a design tool whose
   result is a parameter set saved as a preset, so a visitor's browser never has to run the model.
5. `sampleLabels` shares move into the spec first, and each synth gets a determinism test.
6. The targets are Roland-ROM renders from Munt (the MI2 clips `mi2-154-melody.wav`, `mi2-154-mallets.wav` and
   single notes). They stay local: never commit or ship them, and never put them in a test fixture.

### 10.2 What qjs-sound-2 answered (2026-12-04, read from their code, not run)

- **BeeThree in the browser:** yes. `build/wasm/em-sound.js` is the full `stk` binding built with `-DWASM_MODULES=ON`
  (class table in the wasm, `quickjs-stk.cpp:1683`). Load as `tests/lab/breeder-test.js` does: `const M = await
  require('build/wasm/em-sound.js')(); const stk = M.qjsLoad('stk')`, rawwave path `/third_party/stk/rawwaves/` (the
  tables are embedded). `new stk.BeeThree(sampleRate)`, FM methods `setRatio`, `setGain`, `setModulationSpeed`,
  `setModulationDepth`, `setControl1/2`, `controlChange`, `noteOn`, `noteOff`, `tick`. After init it is synchronous.
  To check: that the `tick(frames)` form exists on FM instruments (`stk-guitar-tick-nan` in their BUGS says it is
  missing on Guitar). The build has 64 MB of fixed memory, so instruments and buffers are reused when rendering many
  notes.
- **Offline labsound:** `suspend(t)` after `startRendering()` finished hangs (not used here). Ended source nodes are
  never released (organ A has no buffer sources, but use a fresh `OfflineAudioContext` per note and drop it). The
  StereoPanner `pan.defaultValue` reads 0.5 (the initial value is 0). Detune automation and WaveShaper have no
  entries, which means untested. A test before any dataset: render one note twice in a process after several hundred
  other notes and diff.
- **What the binding exposes of BeeThree (checked in `quickjs-stk.cpp:1828-1880`):** `setRatio(i, r)`, `setGain(i, g)`
  (i 0 to 3), `setFrequency`, `keyOn`, `keyOff`, `setModulationSpeed`, `setModulationDepth`, `setControl1`,
  `setControl2`, `controlChange`, `noteOn`, `noteOff`, `tick`, `clear`. **Not exposed: the four ADSR times and
  sustain levels and the `twozero` feedback gain**, which glassloom's amendment 3 wants as parameters. Either
  qjs-sound adds them (a qjs-sound change, to ask for), or the renderer is a JS reimplementation of the four-operator
  algorithm. Open. Also: `BeeThree::noteOn` resets the four gains from the amplitude, which overwrites `setGain`
  calls made before it, so the renderer sets the gains after `noteOn`, or uses `setFrequency` and `keyOn`.

### 10.3 FM setters (qjs-sound, 2026-12-04, not yet committed there)

`setAdsr(i, attack, decay, sustain, release)` (i 0 to 3, seconds and a level, `RangeError` above 3) and
`setFeedback(gain)` (the `twozero` gain, default 0.1) work on all seven FM instruments (BeeThree, Rhodey, Wurley,
TubeBell, HevyMetl, PercFlut, FMVoices; a `FmX<T>` template in `quickjs-stk.cpp`), in the qjsm and the wasm builds.
FMVoices `noteOn` and its vowel controls overwrite ratios and gains. `tick(frames)` takes an `StkFrames`, not a bare `Float32Array`. Gains: call
`setGain` after `noteOn` (it resets them), or use `setFrequency`, `setGain(i, g)` for all four, then `keyOn`. In wasm,
`stk.Stk.setRawwavePath('/third_party/stk/rawwaves/')` comes before constructing the instrument.

### 10.4 The organ A settings (glassloom commit 0ec3e0d, `single` since ea0bbea, `app/synth/keys.js`, main)

Entry points, offline, no DOM or worklet: `makeVoice(ctx, 'organ', settings)` and `v.setOrgan(settings)` (merges,
applies from the next note). Every value is optional; omitted is today's sound. Render with `play(midi, t, dur, vel,
false)`; the total render must exceed `dur * 1.1 + max(0.12, 4 * release)`. A fresh `OfflineAudioContext` per note.

| Setting | Default | Range | Meaning |
|---|---|---|---|
| `bars[5]` | 0.7 1 0.8 0.55 0.3 | 0..1.5 | drawbar levels: sub (x0.5), 1st, 2nd, 3rd, 4th; the upper three are scaled by `bright` |
| `cents[5]` | 0 0 0 0 0 | -100..100 | detune per drawbar |
| `clickLevel`, `clickDecay` | 0.5, 0.025 s | 0..1.5, 0.005..0.1 | the 3rd-harmonic click |
| `attack`, `release` | 0.004, 0.03 s | 0.001..0.05, 0.005..0.2 | key-down ramp, fall time constant |
| `amp` | 0.11 | 0.02..0.3 | peak gain before the drive; not in the spec |
| `level`, `drive` | 0.6, 0.55 | 0..1 | output gain (x3) and overdrive pre-gain (0.5 + drive * 5), into a tanh shaper |
| `leslieRate`, `leslieDepth` | 1.5..7.5 Hz, 5..14 cents | 1.5..8, 0..30 | vibrato |
| `bright` | 0.5 | 0..1 | factor on drawbars 2 to 4: 0.3 + bright * 1.1 |

Fixed after the note: bandpass 2500 Hz Q 0.5, drive, lowpass 5000 Hz.

The spec has 19 parameters: `bars` (5), `cents` (5), `clickLevel`, `clickDecay`, `attack`, `release`, `level`,
`drive`, `leslieRate`, `leslieDepth`, `bright`. `amp` is left out: it scales the signal before the drive, so it trades
off against `drive` and the model could not tell them apart. `bars[2..4]` and `bright` overlap (a drawbar level
against the factor on drawbars 2 to 4); both stay, and the search around the model's guess settles it. The spec
records the glassloom commit it was made against.

### 10.5 The BeeThree spec (built 2026-12-04, step 2)

`nn/synths/beethree.json`, renderer `nn/synths/beethree.js`, test `tests/beethree-test.js`. Stab protocol: 22.05 kHz,
0.7 s with a gate of 0.15 s, MIDI 36 to 84 (widened from 48 on 2026-12-04, the organ chord notes are E2 to G3); the mel input is 29 frames x 48.

19 parameters, operators numbered 1 to 4 as in `BeeThree.cpp` (STK index 0 to 3):

| Group | Parameters | Range | Instrument default |
|---|---|---|---|
| gains | `op1Gain` .. `op4Gain` | 0..1 | 0.758, 0.758, 1, 0.758 |
| ratios | `op1Cents` .. `op4Cents`, offsets from 0.999, 1.997, 3.006, 6.009 | -40..40 cents | 0 |
| feedback | `feedback` (`setFeedback`, the `twozero` gain) | 0..0.5 | 0.1 |
| envelopes of operators 3 and 4 | `opNAttack` 0.002..0.1 s, `opNDecay` 0.001..0.5 s, `opNSustain` 0..1, `opNRelease` 0.005..0.3 s (log for the times) | | op3 0.005, 0.003, 1, 0.01; op4 0.005, 0.001, 0.4, 0.03 |
| vibrato | `vibDepth` 0..0.3, `vibSpeed` 0.5..12 Hz | | 0, 6 |

The envelopes of operators 1 and 2 stay at the instrument's values. `off` shares: the four gains 0.15, `feedback`
0.3, `vibDepth` 0.5. The renderer sets ratios, gains and envelopes, then `keyOn()` (not `noteOn`, which overwrites the
gains), ticks sample by sample and calls `keyOff()` at the gate.

Checked: with the instrument's own values as parameters the render matches a plain `BeeThree.noteOn(f, 1)` render to
1e-4 of its peak (`tests/beethree-test.js`); deterministic after other renders; a longer release changes the tail;
cents change the sound. `render-dataset.js tools/render-dataset.js out 200 3 nn/synths/beethree.json` made 200
examples in 16 s (0.08 s each, so about 70 minutes for 50 000 on one core), none silent.

Needs `setAdsr` and `setFeedback`, which the installed `stk.so` does not have yet (qjs-sound is not committed or
installed): run with `QUICKJS_MODULE_PATH="$HOME/Sources/quickjs/qjs-sound/build/x86_64-linux-gnu;/usr/local/lib/x86_64-linux-gnu/quickjs;/usr/local/lib/quickjs"`
and qjs-modules' own `build/x86_64-linux-gnu/qjsm` while the installed qjsm is broken. The raw waves come from
`STK_RAWWAVES` or the qjs-sound checkout.

### 10.6 The glassloom organ spec (built 2026-12-04, step 3)

`nn/synths/glassloom-organ.json`, renderer `nn/synths/glassloom-organ.js`, test `tests/glassloom-organ-test.js`. The
renderer imports glassloom's `app/synth/keys.js` (`GLASSLOOM_SYNTH` names the directory, default
`~/Sources/glassloom/app/synth`), makes a fresh `OfflineAudioContext` per note (labsound on qjsm, the page's own in a
browser), calls `makeVoice(ctx, 'organ', settings)` and `play(midi, 0, gate / 1.1, 1, false)` and returns the
channel. `render()` is async. The spec records `source.commit` ea0bbea.

Stab protocol: 22.05 kHz, 0.8 s with a gate of 0.15 s (the release tail is `max(0.12, 4 * release)` after the key),
**MIDI 36 to 90**. The voice plays a triad below `SPLIT` = 66; the renderer passes glassloom's `single: true`, so every
note is one note (the organ chord notes of 10.7 are MIDI 40 to 55). The spec records glassloom commit `ea0bbea` (`single`,
committed 2026-12-04). The mel input is 33 frames x 48.

19 parameters, the settings of section 10.4 without `amp`: `bar0` .. `bar4` (0..1.5), `cents0` .. `cents4` (-100..100),
`clickLevel` (0..1.5), `clickDecay` (0.005..0.1 s, log), `attack` (0.001..0.05 s, log), `release` (0.005..0.2 s, log),
`level`, `drive`, `bright` (0..1), `leslieRate` (1.5..8 Hz), `leslieDepth` (0..30 cents). `off` shares: `bar0`,
`bar2`..`bar4` 0.25, `bar1` 0.1, `clickLevel` 0.3, `leslieDepth` 0.3.

Checked: with the voice's own defaults as parameters (leslieRate 5.1 Hz and leslieDepth 10.4 cents are what its wah
ring 0.6 gives) the render equals `makeVoice(ctx, 'organ')` exactly; 300 other renders in between leave a note
sample-identical; a drawbar and the release change the sound. 400 dataset examples took 41 s (0.1 s each), none silent.
The voice's peak is 1.9 (level and drive take it above 1); that is fine for a log-mel target. Memory over a 50 000 note
run is not measured. Runs with the installed `/usr/local/lib/x86_64-linux-gnu/quickjs` and qjs-modules' own qjsm (the
installed qjsm is broken, 2026-12-04); no qjs-sound build is needed.

### 10.8 ONNX export and the ort runner (built 2026-12-04, step 4)

- `train/onnx_export.py model.nnw [model.onnx]` writes the `.onnx` and a `.meta.json` (the `.nnw` meta: spec, feature
  config, pitch scaling, head layout); `train/synth-params.py` calls it at the end of a run (`--no-onnx` skips it). The
  graph takes the raw log-mel `mel` [batch, frames, nMels] and `midi` [batch] and returns the raw head `out`; the
  normalisation of both inputs is in the graph, the sigmoid and argmax stay in JS (`decodeHead` in
  `nn/models/synth-params.js`). The metadata travels in the sidecar because `Session` does not expose the model's
  custom metadata. Batch is dynamic, the frame count is fixed by the protocol.
- `nn/models/synth-params-ort.js`: `SynthParamsOrt.load(bytes, meta)`, `forward()` and `predict()` return Promises. It
  imports `Session` and `Tensor` from `'ort'`: the native module on qjsm, `web/ort-web.mjs` in a page (import map) and in
  node (`node --import ./web/register-ort.mjs`, hooks in `web/ort-hooks.mjs`). `matchNoteAsync` awaits `predict()`, so
  both model classes work with it.
- Checked on the existing Case 4 model: ort.so against PyTorch 9.5e-6, against the pure-JS model 1.6e-5, same decoded
  labels on 16 inputs, 1.9 ms per note on ort (1.6 s for the pure-JS model on a loaded machine);
  `tests/synth-params-ort-test.js`. The same runner in node on onnxruntime-web, through the shim: 8.6e-6 and 1.3e-5
  (`web/synth-params-ort-test.mjs`). The browser page is step 5.

Training waits for the user.

Order: (1) generalise spec and renderer loading and the stab protocol, with `stkpatch` as the regression check;
(2) the BeeThree spec, adapter, determinism test and model on qjsm; (3) the organ A adapter on labsound, async refine,
model; (4) ONNX export and the runner; (5) the browser page. Cross-session: qjs-sound-2 (is BeeThree reachable in the
wasm build, offline labsound limits; asked 2026-12-04), glassloom (organ voice options).

### 10.7 Which sound is the target (glassloom, 2026-12-04)

Correction to 10.1: the user's organ is the MT-32 **ch6 program 9 (Elec Org 2) chord stabs**, not the ch8 line (program 103
is a xylophone). Mallets are ch5 program 97 (Vibe 1). A chord is several notes of one timbre, so the single-note
model covers it: match the organ per note. Targets (local only, Roland renders, never commit or ship):
`/mnt/data/Games/MonkeyIsland/MIDI/clips/elecorg2-{E2-midi40,B2-midi47,E3-midi52,G3-midi55}-gate150ms.wav` (the chord's
notes) and `vibe1-{Fs4-midi66,A4-midi69,B4-midi71}-...wav`; mono, 22.05 kHz, 1.0 s, gate 150 ms, velocity 100, low peaks (use
`match-synth.js --peak`). `mi2-154-organ-chords.wav` (ch6 only, 13 s) is for listening and later phrase work.

Open: how closely each organ can match a real organ recording (a target that is not a render of either patch; the MI2
clips are exactly that); a chord is not one note, so a chord protocol is not covered by the single-note model (see 10.7: matched per note).

### 10.9 The browser page (step 5, started 2026-12-04, in progress)

Files: `web/inverse-synth.html` (page, import map for `ort`, `onnxruntime-web` and `stk`), `web/inverse-synth.js`
(`loadModel`, `loadSpec`, `randomPatch`, `noteFromFile`, `preset`, `play`, `selftest`), `web/inverse-synth.json` (the
models and specs it offers), `web/serve.mjs` (dev server: this checkout at `/`, qjs-sound at `/qjs-sound/`, glassloom
at `/glassloom/`, 127.0.0.1 only), `web/stk-wasm.mjs` (the `'stk'` module from the qjs-sound wasm build through the lab's
`loadWasm`), `web/inverse-synth-browser-test.mjs` (headless Chrome over the DevTools protocol, opens
`?selftest&refine=N`, reads `#out`). Shared code that must run in a page: `nn/synths/match-core.js` (`cutNote`,
`matchNoteAsync`), `nn/pitch.js` (pure-JS YIN, replaces aubio), the renderers without `std`. A saved result is a preset
`{ synth, source, midi, params }`.

Checked in headless Chrome 158 (2026-12-04), one render each, same patch as the native run:

| renderer | native (qjsm) | browser | note |
|---|---|---|---|
| beethree | sum 321.3032 | 321.3032 | identical to 4 decimals |
| glassloom-organ | peak 1.932 | peak 1.197 | the browser's own `OfflineAudioContext` is not labsound: another graph implementation (levels, filter shapes). A model trained on labsound renders would not match this audio. Either train on the browser's renders, or compare the two before using the page for the organ |
| stkpatch | sum 179.9255 | 179.3755 | the noise source differs (libc `rand`), the rest agrees |

Findings in the qjs-sound wasm build (qjs-sound is not ours to edit, to tell qjs-sound-2):

- `BiQuad.tick(frames)` and `Echo.tick(frames)` read zeros when JS wrote the buffer: `loadWasm()` switches off the copy of
  JS typed arrays into C (`qjsMirrorIn(false)`). Renders must not write into a `StkFrames` and pass it to C.
- Each `StkFrames.buffer` view that was taken stays registered and slows every later call into C, about 5 us clean, 66 us
  after five buffers, and freeing them does not help. A render with six buffers took 15 to 45 s (300 us per call).
- `tick()` per sample works and costs about 10 us per call, so the renderer ticks one sample per call and uses no
  `StkFrames` at all (`nn/synths/stkpatch.js`).

State (2026-12-04, later): `stkpatch.js` ticks every sample per call. Native output is unchanged (sums 179.9255 and
1361.9430, `tests/stkpatch-test.js` passes). In the browser a render takes 0.25 to 0.7 s (15 to 45 s before). The page
self-test (`node web/inverse-synth-browser-test.mjs 24`) passes: model load, a random patch, predict, search; distance
3.15 dB, which equals the guess because 24 renders are less than one search generation.

Item 2, the search in the page (2026-12-04): same patch (seed 5, MIDI 74), native pure-JS model against the page on
onnxruntime-web. Native: 30 renders 4.276 to 3.914 dB, 200 renders to 2.736 dB (288 s on a loaded machine). Page: guess
3.146 dB, no candidate beat it in 27 or 100 renders; the candidate distances are spread as natively (3.7 to 17.7 dB), so
the search is not broken: the page's target is its own render, whose noise differs from the native one (another libc), so
the model's guess differs (3.146 against 4.276). A 200-render search on the page aborts with `Aborted(OOM)`: the wasm heap
is fixed at 64 MB and fills after about 338 renders (about 190 KB per render; qjsm stays flat at 14.8 MB RSS over 300
renders). qjs-sound-2 was told (2026-12-04). Until the heap grows, a search in the page is limited to about 250 renders.

The page counts every render against one budget of 120 (`rendersLeft()` in `web/inverse-synth.js`), shared by all synths,
caps a search to what is left and says so in the status line; at zero it asks to reload. The first heap failure moved
between runs (render 293, then 197; 338 for random patches), so the limit keeps a wide margin. A search asked for 400
renders is capped and ends cleanly: guess 3.146 to 2.880 dB (twice, same result). The search swallows a failing render as a
bad score (1e3), so without the budget a dead heap looked like "no improvement".

Self-test of the two synths without a model (`node web/inverse-synth-browser-test.mjs 24 beethree|glassloom-organ`, 2026-12-04):
renders one patch twice and checks finite samples, not silent and equal to 1e-5 of the peak. BeeThree (seed 5, MIDI 46):
checksum 321.3032, the same as qjsm, repeats exactly. glassloom organ (seed 5, MIDI 50): checksum 666.6 in Chrome against
1019.8 on labsound (a third less), peak 0.46, repeats to 5.8e-7 (labsound repeats exactly). So an organ model trained on
labsound renders would see different audio in the page: train on one of the two (open question in `TODO.md`).

A recording in the page (2026-12-04): the 7 local Roland clips of 10.7 went through `noteFromFile` (decode, resample, cut at
the first sound, peak -9 dBFS, `estimateMidi`) in headless Chrome, then the model's guess (no search) and `preset()`. The
pitch of all 7 is within 0.06 semitones of the known note (40, 47, 52, 55, 66, 69, 71). With the YIN threshold at 0.15 the
low organ note E2 (MIDI 40, 82 Hz, a strong second harmonic) came out an octave high (51.99); the default is now 0.1, with
one retry at 0.2 when no frame passes (`nn/pitch.js`). The model's guess for these sounds is 5.9 to 26.5 dB away: the
subtractive STK patch cannot make a Roland organ or vibraphone, which is what the organ and BeeThree models are for. The
clips stay local (never a fixture); `tests/pitch-test.js` has a synthetic low note with a strong second harmonic, which
also passed with the old threshold, so it does not reproduce the clip failure.

The organ on labsound against the browser's `OfflineAudioContext` (2026-12-04): 30 random patches of the spec (seeds 100
to 129), the same labels and notes, log-mel as the model sees them (mean absolute difference over the 33 x 48 cells):

| | distance |
|---|---|
| the same patch, labsound against Chrome | 44.5 dB mean (min 25.3, max 59.6) |
| two different patches, both on labsound | 10.1 dB mean |
| the same patch after removing the mean level of each | 18.1 dB |

So the engine matters more than the patch. Where it comes from: during the note (frames 0 to 7) labsound has about 26 dB
more energy than Chrome in most bins, the gap grows with frequency (7 dB in the lowest bin, 40 to 52 dB above bin 6), as if
labsound's oscillators and shaper are not band-limited; after the note labsound keeps a residual (about -23 dB) while
Chrome is silent (65% of its cells sit at the -80 dB floor, 2% on labsound). Peak amplitudes are close (median ratio 0.84),
so a level fix does not help. The page runs the real glassloom voice, so the labsound-trained model would be tuned for a sound
the instrument does not make in a browser. A decision for the user, see `TODO.md`: train the organ on Chrome renders (a
headless Chrome behind the render tool, one `OfflineAudioContext` per note as in the page), keep labsound for the command
line only if labsound is changed to match, or accept that the organ model is browser-only.

### 10.10 The organ is trained on Chrome renders (option a, built 2026-12-04)

Decision of the user (2026-12-04, after the measurement above): the training data of the glassloom organ comes from the
browser's own `OfflineAudioContext`, because that is the instrument. `tools/render-dataset-browser.mjs <out.nnw> <count>
<seed> [synth.json] [--batch N]` does what `tools/render-dataset.js` does with the same example seeds (`seed * 1000003 + i`),
the same labels and notes and the same `.nnw` format (`meta.engine` is `'chrome'`), but renders in headless Chrome:
`web/render-dataset.html` exposes `renderBatch(specUrl, seed, from, to)` and renders with the spec's own renderer and the same
log-mel code; node batches the calls and writes the file. `web/chrome-cdp.mjs` (start Chrome, `evaluate`, `logs`, `close`)
is shared with `web/inverse-synth-browser-test.mjs`; `web/serve.mjs` serves this checkout, qjs-sound and glassloom.

- Checked: labels and notes equal those of `tools/render-dataset.js` for the same seed (20 examples, seed 7), the features
  differ by 48.4 dB (the engines), two Chrome runs differ by at most 0.03 dB; 200 examples in 6.9 s including start-up, so
  about 25 minutes for 50 000. `web/render-dataset-browser-test.mjs` checks a 6-example run.
- Chrome renders no wasm, so the 64 MB heap limit of the STK build does not apply to this tool (for the STK BeeThree
  the wasm build would: its dataset is rendered by `tools/render-dataset.js` on qjsm).
- Not changed yet: `tools/eval-synth.js` and `tools/match-synth.js` render with labsound on qjsm. For the organ model they
  must render in Chrome too, or the page does the matching (it does: `web/inverse-synth.html` with the organ model once it is
  trained). Training still waits for the user.

The wasm findings are fixed (qjs-sound-2, build of 2026-12-04 08:48, checked here): the heap grows (`ALLOW_MEMORY_GROWTH=1`),
the dropped `Echo` and `JCRev` are freed, `tick(frames)` sees what JS wrote and a taken `.buffer` no longer slows each call.
400 STK patches rendered in wasm without the budget (80 s, 0.2 s each; the old build died at about 300), and a search of
400 renders in the page runs uncapped: 3.146 to 2.180 dB (it was 2.880 dB when capped at 120). The page budget is a guard
now, 1000 renders. The renderer still ticks one sample per call (works on both builds); `StkFrames` could be used again.

### 10.11 Is labsound not WebAudio compatible? (question of the user, 2026-12-04)

Labsound implements the WebAudio API, so the code of the organ (`keys.js`) runs on both engines unchanged. The output is
not the same: for one patch the log-mel distance between labsound and Chrome is 44.5 dB (10.9), labsound has about 26 dB
more energy in most bins during the note and keeps a residual of about -23 dB after it, where Chrome is silent. The cause is
not found. A guess, not tested: labsound's oscillators or waveshaper are not band-limited. A gap this size looks more like a
bug than a legitimate difference, so the first pending task is to render the parts of the voice one at a time in both
engines (oscillator types and `PeriodicWave`, the waveshaper, the filters, the gain chain, the tail) and compare their
spectra. If the cause is a labsound bug, it is fixed in qjs-sound (the command line then renders the organ on labsound again
and the Chrome dataset tool stays an option); if not, the tools get a Chrome engine (10.10).


Result (2026-12-04, `node tools/engine-blocks.mjs`: nine blocks of the voice, each on labsound and in Chrome, 440 Hz at
22050 Hz): oscillator, `setTargetAtTime` envelope, band-pass, low-pass, detune vibrato and `stop()` agree within 1 to 2 dB.
The WaveShaper with `oversample = '2x'` does not: 3 to 6 kHz at -28.6 dB re the fundamental against -63 dB in Chrome, 6 to
11 kHz -26.5 against -123 dB, peak 1.21 against 1.03; with `'none'` labsound agrees with Chrome. Fed silence the 2x shaper
outputs a tone (peak 0.21, -30 dB tail, Chrome -128 dB), which is the residual after the note. The whole chain (envelope,
band-pass, gain, shaper 2x, low-pass) has a tail of -32.8 dB against -128 dB. So the cause is a labsound bug in the 2x
oversampling, not the voice. Also seen, not isolated: a gain with `setValueAtTime(0.5, 0)` and `setTargetAtTime(0, 0, 0.025)`
peaks at 0.8775 on labsound against 0.488 in Chrome. Reported to qjs-sound (fix in the bundled labsound) and glassloom
(keys.js stays as it is). After a fix: rerun `engine-blocks.mjs` and the 30-patch measurement of 10.9.

After the fix (2026-12-04, qjs-sound: `UpSampler::process` looped one frame short and never wrote the last odd slot of each
128-frame block, which the shaper reshaped in place every block): `engine-blocks.mjs` shows the 2x shaper equal to Chrome
(peak 1.0312 against 1.0311, 3 to 6 kHz -62.4 against -63.2 dB), and the 30 organ patches (seeds 100 to 129) differ by 9.06
dB mean log-mel between labsound and Chrome (min 3.56, max 22.73), down from 44.5 dB. Still open, reported to qjs-sound: the
shaper curve is looked up at the nearest entry instead of interpolated (silence gives -59 dB DC against -128 dB in Chrome, the
tail of the whole chain is -59.1 dB) and the `setTargetAtTime` peak at t = 0 (0.8775 against 0.488).

Second fix (2026-12-04, qjs-sound): the curve is interpolated at (N-1)/2*(x+1) and clamped, and a `SetTarget` after another
event evaluates the spec formula (before, a GainNode skipped its first render quantum and the decay started from 1 instead of
the value set). Now silence through the shaper is -128 dB like Chrome, the chain tail -117.7 dB, and the 30 organ patches differ
by 5.35 dB mean log-mel (min 1.6, max 16.8; 44.5 dB at the start). Left: the click (`setValueAtTime(0.5, 0)` then
`setTargetAtTime(0, 0, 0.025)`) peaks at 0.347 against 0.488 and has 20 to 40 dB more high-frequency energy, so the first
render quantum still starts decayed; asked qjs-sound.

Result (2026-12-04, later): the cause was in labsound, not in the voice, and qjs-sound fixed all of it (patches in
`qjs-sound/patches/`). In the order found: (1) `UpSampler::process` left the last odd slot of each 128-frame block unwritten, so
the 2x/4x WaveShaper replayed a stale sample every block (broadband distortion, a tone after silence); (2) the shaper curve was
read at the nearest entry instead of interpolated (DC of -59 dB from silence); (3) `setTargetAtTime` after another event restarted
from the param default; (4) the scheduler skipped the first render quantum of every node and faded each node in and out over 64
samples (a source and a gain in series faded in as a square), neither is in Web Audio; (5) the sample frame was off by one in
every odd quantum (`SamplingInfo::current_sample_frame` used its low bit as the epoch index), a one-sample step per quantum;
(6) the OscillatorNode read frequency through the dezippered `smoothedValue()`, so a sine slid from 440 Hz towards its set
frequency (3000 Hz came out at 2717 Hz after one second): flat by up to 9% above 800 Hz, which is why high notes differed most.
Steps of the 30-patch distance (labsound against Chrome, mean log-mel over 33 x 48 cells, seeds 100 to 129): 44.5 dB, 9.06, 5.35,
5.06, 5.04, then 0.16 dB (max 0.5). Two different patches are 17 dB apart, so the engines now agree far below the patch
spread. `node tools/engine-blocks.mjs [hz]` shows every block of the voice on both engines. Open in labsound, not used by the
organ: BiquadFilterNode and ConstantSourceNode still read smoothed params. The sawtooth waves were fixed later (qjs-sound,
PeriodicWave tables as in Chrome, see `doc/models/graph-blocks.md`); a sawtooth through band-pass and low-pass now has a 4% lower
peak than Chrome (0.3599 against 0.3762) and bands within 0.8 dB.
