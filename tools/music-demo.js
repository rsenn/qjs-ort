// music-demo.js - plays a scripted game scenario through the music engine into a .mid file
//
//   qjsm tools/music-demo.js [race|workshop] [tune.mid] [out.mid]
//   fluidsynth -ni /usr/share/sounds/sf2/FluidR3_GM.sf2 out.mid -F out.wav -r 22050
import * as std from 'std';
import { parse, write } from '../lab/smf.js';
import { cueSet } from '../music/cueset.js';
import { Player } from '../music/player.js';
import { Director } from '../music/director.js';

const [, scene = 'race', src = 'tests/music/skeleton.mid', dst = 'out/music-demo.mid'] = scriptArgs;
const f = std.open(src, 'rb');
f.seek(0, std.SEEK_END);
const size = f.tell();
f.seek(0, std.SEEK_SET);
const buf = new ArrayBuffer(size);
f.read(buf, 0, size);
f.close();

const cue = cueSet(parse(buf).song);
const player = new Player(cue);
const director = new Director(cue);

// seconds -> game state: a race with a start, a climb, a red zone, a failure and a finish
const race = t => (t < 8 ? { rpm: 0.2 } : t < 24 ? { rpm: 0.2 + 0.7 * ((t - 8) / 16), speed: (t - 8) / 16 } : t < 32 ? { rpm: 0.95, danger: 0.8 } : t < 40 ? { event: 'failure' } : t < 48 ? { rpm: 0.5, speed: 0.4 } : { event: 'finish' });
const workshop = t => (t < 10 ? { activity: 0 } : t < 24 ? { activity: 0.8 } : t < 32 ? { activity: 0.8, dialogue: 1 } : t < 44 ? { activity: 1 } : { activity: 0.1 });
const state = scene == 'workshop' ? workshop : race;
const beatMs = 60000 / cue.bpm;
const events = [];
let t = 0;

for(let beat = 0; t < 56000; beat++) {
  player.setTarget(director.step({ scene, ...state(t / 1000) }));
  events.push(...player.advance(beatMs));
  t += beatMs;

  if(beat % 8 == 0) console.log(`${(t / 1000).toFixed(1).padStart(5)}s intensity ${director.intensity.toFixed(2)} bpm ${player.bpm.toFixed(1)} gains ${player.gains.map(g => g.toFixed(1)).join(' ')}`);
}

events.push(...player.allOff());

// absolute ms to ticks: one tick is one ms at 120 bpm and ppq 500
const track = { end: Math.ceil(t) + 2000, events: events.map(e => ({ tick: Math.round(e.ms), bytes: e.bytes })) };
const song = { format: 1, ppq: 500, tracks: [{ end: 0, events: [{ tick: 0, meta: 0x51, data: Uint8Array.of(0x07, 0xa1, 0x20) }] }, track] };
const out = std.open(dst, 'wb');
const bytes = write(song);

out.write(bytes.buffer, bytes.byteOffset, bytes.byteLength);
out.close();
console.log(`wrote ${dst}: ${events.length} events, ${(t / 1000).toFixed(0)} s, ${scene}`);
