# Composing with skytnt/midi-model-tv2o-medium

Written 2026-11-29. Code: `lab/midi-model.js`, `examples/midi-model.js`, the `.compose` directive of `ort-shell`,
`tests/midi-model-test.js`. The model: https://huggingface.co/skytnt/midi-model-tv2o-medium (Apache-2.0).

## How it works

- **Model.** Two ONNX networks. A 12-layer base net reads one event at a time. A 3-layer token net then picks the
  next event's type and parameters.
- **Port.** The tokenizer (MIDITokenizerV2, rows of 8 tokens, vocabulary 3406) and the generation loop of SkyTNT's
  `app_onnx.py` are ported to `lab/midi-model.js`, with the key/value caches fed back between steps. It also has a
  small MIDI file reader and writer, which since 2026-12-05 go through the shared SMF module `lab/smf.js` (a verbatim copy of
  `qjs-sound/lib/smf.js`, do not edit it). The model runs at about 10 events per second on the CPU.
- **Download.** The model files are about 940 MB (`onnx/model_base.onnx` 822 MB, `onnx/model_token.onnx` 117 MB) and go
  to `models/skytnt--midi-model-tv2o-medium/` (git-ignored).
- **On the web.** The [playground](playground.md#music) runs the same code as its "Make music" task
  (live on ort.transistorisiert.ch since 2026-11-29), stepping the model one event at a time so other visitors are
  not blocked.

## Example

```
qjsm examples/midi-model.js --patch 0,33,48 --drums --events 300 --seed 3
qjsm examples/midi-model.js --from song.mid --events 200
```

## In the shell

```
ort> .compose --fetch --patch 0,33,48 --drums --events 300 --seed 3 --play
ort> .compose --from song.mid --events 200
```

- `--from`: the model continues a `.mid` file and keeps its instruments.
- `--fetch`: downloads the model the first time.
- Loading: the model stays loaded between calls, so only the first call pays the load time.
- Output: the result goes to `out/midi-model/compose.mid` and `.wav` (`--out PATH` changes it). The `.wav` is
  normalised to a -1 dBFS peak: fluidsynth's default gain leaves a sparse piece about 20 dB down.

## Soundfont

fluidsynth needs a General MIDI soundfont. Pick one with `$SOUNDFONT` or `.set soundfont FILE`, otherwise the
search tries the real GM fonts first (`default-GM.sf3`, `TimGM6mb.sf2`, ...).

On this machine the system `FluidR3_GS.sf2` is a 3 MB stub with no instruments in it ("No preset found"), so the
first `.wav` files were silent. It is last in the search now, and a font without presets fails with a clear message
instead of producing silence.

## Other ways to play with it (ideas, not tried)

- **Live jam.** Capture notes from `portmidi`, turn them into events with `notesToRows` (already there), and let the
  model answer. This is Case 1's realtime loop (`AM-DNN-CASES.md`). About 10 events per second is probably enough
  for phrase-by-phrase call and response, but it has not been tried.
- **Layering.** Run `.compose --from` on its own output to add a part at a time.
