# Game music engine: work and context (paco-paco)

Status 2026-12-22: first slice committed (b01d53c). Design details and rules: `doc/dynamic-music.md`. Open work:
`TODO.md`, section "Dynamic music for paco-paco".

## The request

The author (Roman) wants the music of his game to follow the situation like LucasArts' iMUSE (Monkey Island 2): the
arrangement changes with the game state. First idea: a model in ONNX Runtime or a simpler engine inside a JS SDL2
game that chooses MIDI sequences, aware of instruments and musical content, and maybe sequences incidental MIDI.

Decisions (2026-12-22):

- **Layers only**: a hand-composed tune is split into layers (tracks); no generated notes for now.
- **Tempo varies** with the state. MIDI plays at any tempo, so this is free in the engine; the "no tempo change inside
  a loop" rule of the game's authoring guide only concerns the file.
- **Layering first**, scenes **workshop and race** first.
- Plain JS inference for the later net (`nn/nn.js`, `.nnw` weights), not ORT, in the game. ORT stays a training and
  cross-check tool.
- Placement: built here in `qjs-ort`, runtime copied to `paco-paco/src/audio/` later (my assumption, the author did
  not object). Prototype playback through FluidSynth (`fluidr3` ALSA port) and offline `fluidsynth -F`.
- Commit rule of this project: no `Co-Authored-By`/`Claude-Session` trailers.

## The game (from the `paco-paco` session and its docs, `~/Sources/paco-paco`)

- Retro LucasArts/Street-Rod-style point-and-click plus build-and-race game, 640x400 indexed palette, set in an
  Amazonas valley. The player scavenges wrecks, barters, builds a "Paco Paco" truck in a workshop and races it in the
  Mardi Gras gauntlet. Tone: warm, no crime, violence or crude content.
- Planned state flow: `title -> nameEntry -> map -> (backyard|workshop|garden|plantation|street|townhall|mardi) ->
  puzzles -> race -> ending`. A day has 3 slots, the calendar about 120 days. Race events: drag, off-road, hill climb;
  shift mini-game with a tach and red zone; failures (over-run, burned clutch, broken axle, abort screen).
- Code state: almost nothing in `src/` yet (SDL loop, framebuffer demo). The state the director could use is a design
  so far. The motor synth (`src/audio/motor.js`) already has continuous rpm, load, throttle, gear.
- Audio decided there: three layers mixed in JS and pushed with `SDL_QueueAudio` (mono s16, 22050 Hz, no callbacks, no
  SDL_mixer): music = MIDI rendered at runtime through a free GM SoundFont, motors = runtime synth, F/X = synth or own
  samples. No music renderer exists yet (own JS SF2 renderer recommended, FluidSynth via ffi is the alternative).
- Authoring: Rosegarden, FluidSynth service with FluidR3_GM (MIT, may ship), the AWE32 font is for authoring only.
  Tunes: at most 8 to 10 tracks, loops on bar lines, velocity 70 to 100, CC7 90 to 110, CC91 30 to 50. The only tune is
  `assets/music/src/paco_skeleton.mid` (108 bpm, A minor, 8 bars, 9 layers).
- Hard rules there: nothing ripped from the documentary, static ES modules with `.js` extensions, no browser globals
  outside `src/platform/web.js`, no real builder's name in game text, no features or modes the author did not ask for.
  Platforms: desktop, Android arm64 (qjsm + SDL2), web/iOS (WebAudio). No numeric CPU budget written down.

## What is built (qjs-ort)

`music/cueset.js`, `music/player.js`, `music/director.js`, `tests/music-test.js` (13 checks, all pass),
`tests/music/skeleton.mid` (copy of the skeleton tune), `tools/music-demo.js`. Pure JS (the demo and test use `std`).
Checked offline through FluidSynth; **not heard by a human yet**.

## Next, in order

1. The author listens to `out/music-demo.wav` (`qjsm tools/music-demo.js race|workshop`, then fluidsynth) and judges
   layer order, fade speed, tempo range (0.88 to 1.2), the one-bar reaction time.
2. The author composes the workshop and race tunes as tagged layered Rosegarden files.
3. Cue-set switching between scenes (bar-quantised crossfade or bridge clips; key and tempo must agree).
4. Fix the director state vector with the `paco-paco` session once game code exists; build the logging tool (state
   sliders, live play, chosen layer mix logged).
5. Train the net by imitation (PyTorch, `train/`), export `.nnw`, infer with `nn/nn.js`; keep the rule director as
   fallback.
6. Hand the runtime to `paco-paco/src/audio/` with the author's agreement.

Open question to the author: should the same state sound different on each visit (random layer subsets)?
