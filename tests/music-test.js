// music-test.js - music/ cue set, player and director on a layered tune
import * as std from 'std';
import { parse } from '../lab/smf.js';
import { cueSet, gain } from '../music/cueset.js';
import { Player } from '../music/player.js';
import { Director } from '../music/director.js';

const path = scriptArgs[1] ?? 'tests/music/skeleton.mid';
const file = std.open(path, 'rb');
file.seek(0, std.SEEK_END);
const size = file.tell();
file.seek(0, std.SEEK_SET);
const buf = new ArrayBuffer(size);
file.read(buf, 0, size);
file.close();

const cue = cueSet(parse(buf).song);
let fails = 0;

function check(name, ok, info = '') {
  if(!ok) fails++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${info ? ' ' + info : ''}`);
}

// plays a scenario of [seconds, intensity, bpm] steps, advancing in chunks of chunkMs
function play(scenario, chunkMs) {
  const p = new Player(cue);
  const out = [];
  const bpms = [];

  for(const [sec, intensity, bpm] of scenario) {
    p.setTarget({ intensity, bpm });

    for(let left = sec * 1000; left > 0; left -= chunkMs) {
      out.push(...p.advance(Math.min(chunkMs, left)));
      bpms.push(p.bpm);
    }
  }

  out.push(...p.allOff());

  return { out, p, bpms };
}

check('cue set', cue.layers.length == 9 && cue.bars == 8 && cue.barTicks == 3840, `layers ${cue.layers.length} bars ${cue.bars} bpm ${cue.bpm}`);
console.log(cue.layers.map(l => `  ${l.role.padEnd(8)} on ${l.on.toFixed(2)} ${l.perBar.toFixed(1).padStart(5)}/bar ${l.name}`).join('\n'));
check('gain', gain(0, 0) == 1 && gain(0.5, 0.2) == 0 && gain(0.5, 0.5) == 0.5 && gain(0.5, 0.9) == 1);

const noteOns = (r, ch) => r.out.filter(e => (e.bytes[0] & 0xf0) == 0x90 && e.bytes[2] > 0 && (ch === undefined || (e.bytes[0] & 15) == ch));
const key = e => e.bytes.join(',');

// chunk independence: the same stream however the time is cut
const scen = [[4, 0.2, 108], [9, 0.9, 130], [6, 0.1, 100], [20, 1, 108]];
const a = play(scen, 7), b = play(scen, 333);
check('chunk independent', a.out.length == b.out.length && a.out.every((e, i) => key(e) == key(b.out[i]) && Math.abs(e.ms - b.out[i].ms) < 1e-6), `${a.out.length} events`);
check('time ordered', a.out.every((e, i) => i == 0 || e.ms >= a.out[i - 1].ms - 1e-9));

// every note-on has a note-off
const bal = new Map();
for(const e of a.out) {
  const st = e.bytes[0] & 0xf0;
  const k = e.bytes[0] & 15 | e.bytes[1] << 4;
  if(st == 0x90 && e.bytes[2] > 0) bal.set(k, (bal.get(k) || 0) + 1);
  else if(st == 0x80 || st == 0x90) bal.set(k, (bal.get(k) || 0) - 1);
}
check('notes balanced', [...bal.values()].every(v => v == 0), JSON.stringify([...bal].filter(([k, v]) => v)));

// low intensity plays the base layers only, high intensity all of them
const lo = play([[18, 0, 108]], 50), hi = play([[18, 1, 108]], 50);
check('layers by intensity', noteOns(lo).length > 0 && noteOns(lo).length < noteOns(hi).length / 2, `${noteOns(lo).length} < ${noteOns(hi).length}`);
check('melody silent at 0', noteOns(lo, cue.layers.find(l => l.role == 'lead').ch).length == 0 || cue.layers.find(l => l.role == 'lead').ch == cue.layers.find(l => l.role == 'chords').ch);

// tempo moves by at most maxStep per beat and reaches the target
const t = play([[20, 0.5, 140]], 10);
let step = 0;
for(let i = 1; i < t.bpms.length; i++) step = Math.max(step, Math.abs(t.bpms[i] - t.bpms[i - 1]));
check('tempo slew', step <= 1.5 + 1e-9 && Math.abs(t.p.bpm - 140) < 1e-9, `max step ${step.toFixed(2)}, end ${t.p.bpm.toFixed(1)}`);

// a target set in the middle of a bar waits for the bar line
{
  const p = new Player(cue);
  p.setTarget({ intensity: 0, bpm: 108 });
  p.advance(1);
  const before = p.position().gains.slice();
  p.setTarget({ intensity: 1 });
  p.advance(1.5 * 60000 / 108);
  const mid = p.position();
  check('layers switch on bar lines', mid.beat > 0 && mid.gains.every((g, i) => g == before[i]), `bar ${mid.bar} beat ${mid.beat}`);
  p.advance(4 * 60000 / 108);
  check('gains follow at the bar line', p.position().gains.some((g, i) => g > before[i]));
}

// director: smoothing and the rules
{
  const d = new Director(cue);
  let r;
  for(let i = 0; i < 40; i++) r = d.step({ scene: 'race', rpm: 1, danger: 0.5 });
  const high = r.intensity;
  for(let i = 0; i < 3; i++) r = d.step({ scene: 'race', rpm: 0 });
  check('director smooths', r.intensity < high && r.intensity > 0.4, `${high.toFixed(2)} -> ${r.intensity.toFixed(2)}`);
  for(let i = 0; i < 80; i++) r = d.step({ scene: 'race', event: 'failure' });
  check('failure drops intensity and tempo', r.intensity < 0.1 && r.bpm < cue.bpm * 0.9, `${r.intensity.toFixed(2)}, ${r.bpm.toFixed(1)} bpm`);
  for(let i = 0; i < 80; i++) r = d.step({ scene: 'workshop', activity: 1, dialogue: 1 });
  check('dialogue steps back', r.intensity <= 0.16);
}

console.log(fails ? `${fails} FAILED` : 'all ok');
std.exit(fails ? 1 : 0);
