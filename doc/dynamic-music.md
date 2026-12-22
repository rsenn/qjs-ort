# Dynamic music for paco-paco (use case 10)

An iMUSE-style engine: the music follows the game state by switching layers of a hand-composed MIDI tune on bar
lines and by moving the tempo. Decided with the author on 2026-12-22: layers only (no generated notes), tempo varies,
first scenes are the workshop and the race.

## Parts

| File | What | Pure JS |
|---|---|---|
| `music/cueset.js` | splits a Song (`lab/smf.js`) into layers, reads `{role=.. on=..}` tags from track names | yes |
| `music/player.js` | clock, bar-quantised layer gains, tempo slew, note bookkeeping, emits `{ms, bytes}` | yes |
| `music/director.js` | rule baseline: game state to `{intensity, bpm}`; a net replaces `step()` later | yes |
| `tests/music-test.js` | chunk independence, note balance, layers by intensity, bar lines, tempo slew, director | qjsm |
| `tools/music-demo.js` | scripted race or workshop scenario to `out/music-demo.mid` | qjsm |

Listen: `qjsm tools/music-demo.js race && fluidsynth -ni /usr/share/sounds/sf2/FluidR3_GM.sf2 out/music-demo.mid -F out/music-demo.wav -r 22050`.

## Rules the player keeps

- Layers switch on bar lines. The gain of a bar is fixed when the bar starts, it fades linearly from the previous bar's
  gain across the bar (velocity scaling, so layers that share the drum channel stay separate). A layer that fades out
  gets note-offs at the bar line.
- Tempo moves on beat lines by at most `maxStep` bpm (1.5) per beat. MIDI plays at any tempo, so the "no tempo change
  in a loop" authoring rule is only about the file, not the engine.
- The stream does not depend on how the time is cut into `advance()` calls (tested).
- Reaction time is up to one bar for layers, one beat for tempo.

## Tag convention (Rosegarden track names)

`Pan flute {role=ornament on=0.35}`. `on` is the intensity where the layer fades in (0 = always). Without tags the
role comes from channel, program and name words (drums on channel 10, bass programs, "rhythm", "melody", ...), the
drum layers are spread over 0.2 to 0.5 by note density, sparsest first. Roles: drums, bass, chords, counter,
ornament, lead.

## Director input (to be fixed with the game)

`scene`, `rpm`, `speed`, `danger`, `activity`, `dialogue`, `event` (`failure`, `finish`), all 0..1 except the
strings. The trained net takes the same vector and returns the same `{intensity, bpm}`, or per-layer gains directly.
