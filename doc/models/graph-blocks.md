# Case 8, step 1: the block grammar and its interpreters

Status 2026-12-04: built and tested (`tests/graph-test.js`). The idea and the stages are in `doc/AM-DNN-CASES.md` (Case 8).
This page records what exists and what was measured.

## Format

A patch graph is JSON, `nn/graph/graph.js`:

```js
{ nodes: [{ type: 'osc', params: { wave: 'sine', ratio: 1, detune: 0 } }, { type: 'out', params: {} }],
  edges: [{ from: 0, to: 1, slot: 'input' }] }
```

- A node is its index. Edges go from a lower to a higher index, so a graph has no cycle by construction. The last node is
  the only `out`. Every node feeds something, every processor has an input edge. 2 to 8 nodes (`MAX_NODES`).
- Slots: `input` (audio, summed), `freqMod` (osc, filter: adds `amount * f0` Hz), `gainMod` (gain: adds `amount`). An edge
  into a modulation slot has an `amount`. A filter cutoff is modulated by an `lfo` only (below).
- `validate(g)` lists the problems, `check(g)` throws.

## The catalogue (`nn/graph/blocks.js`)

| block | params | slots |
|---|---|---|
| `osc` | wave (sine, sawtooth, square, triangle), ratio 0.25 to 8 (times the note), detune +-50 cents | freqMod |
| `lfo` | wave (sine, triangle, square), rate 0.1 to 20 Hz | none |
| `noise` | none (white, buffer seeded by the node index) | none |
| `gain` | gain 0 to 1.5 | input, gainMod |
| `adsr` | attack, decay, sustain, release (release is the time constant of `setTargetAtTime`) | input |
| `filter` | type (lowpass, highpass, bandpass), ratio 0.25 to 32 (times the note), q 0.5 to 10 (dB for lowpass and highpass) | input, freqMod |
| `shaper` | drive 0 to 1, `tanh(k x + 0.3) - tanh(0.3)`, k = 1 + 7 drive, oversample 2x | input |
| `delay` | time 0.01 to 0.25 s (at least one render quantum, so the loop is legal), feedback 0 to 0.85, mix 0 to 1 | input |
| `out` | none | input |

Params use the format of `nn/synths/params.js`, so `sampleLabels` and `denormalize` work per block.

## Interpreters

- **Web Audio** (`nn/graph/webaudio.js`): `renderGraph(graph, midi, protocol, sampleRate)` on an `OfflineAudioContext` (labsound
  on qjsm, the page's own in a browser), one note, 0.8 s, key down 0.15 s. Every param is set by `setValueAtTime(v, 0)`. The
  result is peak-normalised to -9 dBFS (the targets of a model are, `nn/pitch.js`); `{ normalize: false }` gives the raw samples.
  Web Audio is the reference semantics of the other emitters.
- **Faust** (`nn/graph/faust.js`): `toFaust(graph)` returns `{ dsp, approximations }`. Written from the Web Audio formulas (RBJ
  biquad through `fi.tf2`, exponential release, the same shaper curve). **Not compiled or compared**: no Faust compiler is
  installed here. The test checks the shape of the source only (every node defined, parentheses balanced). `approximations`
  lists what cannot be sample-exact: the non-sine oscillator waves, the noise stream, the shaper's oversampling.
- **Spec bridge**: `specFromGraph(graph)` makes a synth spec (`renderer: ../graph/webaudio.js`, one param `n<i>_<name>` per node
  param and `e<k>_amount` per modulation edge), so a fixed graph runs through the tools that take a spec.

## Generator and tokens

`randomGraph(rng, { maxNodes: 6 })` is seeded and always valid (300 seeds checked). `encode(graph)` gives a list of small integers
(node count, per node a type id and one bin per param, edge count, per edge from, to, slot id and amount bin; 32 bins per float,
edges in canonical order). `decode(encode(g))` is the quantised canonical form and encodes to the same tokens.

## Labsound against Chrome (`node tools/graph-compare.mjs`)

The log-mel distance of the peak-normalised audio, labsound on qjsm against Chrome, same graphs and notes
(`tools/graph-compare.mjs [count [seed]]` or `--file items.json`; the code is `nn/graph/compare.js`, run by both).

- Identical (0.00 dB): sine osc, adsr, gain, shaper (2x), delay, FM, tremolo through `gainMod`, an lfo through `freqMod`, noise,
  noise through a bandpass.
- **Non-sine waves and a delay fed by two sources differed in labsound** and were fixed by qjs-sound (2026-12-04): the
  oscillator used naive formulas and now plays the Chrome PeriodicWave tables (sawtooth at note 84: peak 0.9027 against 0.903 in
  Chrome, was 1.000 and 31 dB off), and a noise buffer source started with 2 channels, which made the channel count ping-pong
  around the delay loop and zeroed the wet path (silent against Chrome 1.98). Before the fix triangle was 1.5 dB, sawtooth 4.2,
  square 9.8 away.
- **After the fixes** (2026-12-04): 22 single-block graphs, all within 1.1 dB (a swept filter 1.06, the rest under 0.3, the
  sawtooth, square, triangle and the delay cases at 0.00); 100 random graphs (seed 2) mean 0.04 dB, worst 1.29 (three filters in
  series); 150 random graphs (seed 3) mean 0.04 dB, worst 0.65. The remaining differences are filter peaks 3 to 7% apart.
  Open in labsound: a loop can still ping-pong its channel count if a source's count drops while it runs (BUGS of qjs-sound,
  not reproduced).
- **Audio rate modulation of a filter cutoff blows up in Chrome** (a resonant biquad, raw peaks of 1e29 and 1.7e5, labsound
  stays at 2 to 6), so the grammar only allows an `lfo` into `freqMod` of a filter.
- Raw peaks reach 10 to 100 with resonant filters and summed sources: the renderer normalises, a dataset must not use raw samples.

So labsound on qjsm can render the graph dataset: the features agree with Chrome to 0.04 dB mean, and the dataset engine can be
the fast one. Check again (`node tools/graph-compare.mjs 100 2`) when labsound is rebuilt.

## Run

```sh
export QUICKJS_MODULE_PATH="build/x86_64-linux-debug;/usr/local/lib/x86_64-linux-gnu/quickjs"
qjsm tests/graph-test.js                       # validation, generator, tokens, spec bridge, 60 renders, Faust source shape
node tools/graph-compare.mjs 100 2             # labsound against Chrome on 100 random graphs
node tools/graph-compare.mjs --file items.json # the same for graphs of your own, [{ graph, midi }]
node tools/engine-blocks.mjs [hz]              # the blocks of the glassloom organ on both engines
```

## Open

The ordered list is in `TODO.md` (use case 8): compile the Faust output, the graph dataset generator, stage 1 (choose the
synth), stage 2 (graph decoder), stage 3 (refine by search), the block set for stage 2, and loose ends (node and browser runs of
the pure parts, a short graph-compare as a test, the 3 to 7% filter peak difference of labsound).
