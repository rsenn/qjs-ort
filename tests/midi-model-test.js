// midi-model-test.js - tokenizer, MIDI file and prompt code of lab/midi-model.js, no model needed (run from the project root)
import { VOCAB, event2row, promptRows, notesToRows, detokenize, writeMidi, readMidi, parseComposeArgs } from '../lab/midi-model.js';

let failed = 0;
const check = (name, ok) => {
  console.log(ok ? 'ok  ' : 'FAIL', name);
  if(!ok) failed++;
};

check('vocabulary is the 3406 of the model config', VOCAB == 3406);
check('note row: event id then parameters', JSON.stringify(event2row('set_tempo', [0, 0, 0, 120]).slice(0, 2)) == JSON.stringify([6, 3 + 6 + 0 + 0]));

/* notes -> rows -> score keeps start, pitch, length and the tempo */
const notes = [
  { start: 0, end: 4, pitch: 60, vel: 100, channel: 0 },
  { start: 4, end: 8, pitch: 62, vel: 90, channel: 0 },
  { start: 40, end: 44, pitch: 36, vel: 80, channel: 9 }
];
const rows = notesToRows(notes, [{ channel: 0, patch: 5 }], 90);
const score = detokenize(rows);
const ns = score.events.filter(e => e.name == 'note');

check('three notes survive', ns.length == 3);
check('times in ticks (480 per beat, 16ths in)', ns[1].t == 120 && ns[2].t == 1200);
check('length and pitch', ns[0].dur == 120 && ns[2].pitch == 36 && ns[2].channel == 9);
check('tempo 90 bpm', score.events.find(e => e.name == 'set_tempo').tempo == 666666);
check('patch change', score.events.find(e => e.name == 'patch_change').patch == 5);
check('bos and padding rows are skipped', detokenize([rows[0], [0, 0, 0, 0, 0, 0, 0, 0]]).events.length == 0);

/* write and read back */
writeMidi('out/midi-model/test.mid', score);

const back = readMidi('out/midi-model/test.mid');

check('file: notes', back.notes.length == 3);
check('file: start and end in 16ths', back.notes[1].start == 4 && back.notes[1].end == 8);
check('file: tempo and patch', back.bpm == 90 && back.patches.length == 1 && back.patches[0].patch == 5);

check('prompt: tempo, patch', promptRows({ bpm: 100, patches: { 0: 0, 9: 128 } }).length == 4);
check('options: --patch', JSON.stringify(parseComposeArgs(['--patch', '0,33', '--drums']).patches) == '[0,33]');
check('options: a bad one throws', (() => { try { parseComposeArgs(['--nope']); } catch(e) { return true; } })());

console.log(failed ? `${failed} failed` : 'all passed');
process.exit(failed ? 1 : 0);
