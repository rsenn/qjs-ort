/* cueset.js: a layered MIDI tune, split into layers a player can switch.
 *
 * Pure JS, no imports, so it runs on qjsm, node, bun, deno and in a
 * browser. The caller parses the file (lab/smf.js) and passes the Song.
 *
 * ```js
 * const cue = cueSet(song);
 * cue.bpm, cue.barTicks, cue.beatTicks, cue.bars, cue.loopTicks
 * cue.layers[i] = { name, role, on, ch, program, perBar, events }
 * ```
 *
 * A layer is one track. Tags go in the track name between braces and
 * override what is inferred from the program, the channel and the name:
 *
 * ```
 * Pan flute {role=ornament on=0.35}
 * ```
 *
 * on is the intensity (0 to 1) where the layer fades in, 0 means always
 * on. The layer comes in over the bar it is switched.
 */

/* tagged: splits a track name into its text and its tags.
 *
 *   string  name  the track name, maybe with a {k=v k=v} block
 *
 *   returns { name, tags }
 */
export function tagged(name) {
  const tags = {};
  const m = /\{([^}]*)\}/.exec(name);

  if(m) {
    for(const kv of m[1].split(/[\s,]+/)) {
      const [k, v] = kv.split('=');

      if(k && v !== undefined) tags[k] = isNaN(+v) ? v : +v;
    }

    name = name.replace(m[0], '');
  }

  return { name: name.trim(), tags };
}

/* role: the role of a layer from channel, program and name.
 *
 *   number  ch       channel 0 to 15, 9 is drums
 *   number  program  General MIDI program 0 to 127 or -1
 *   string  name     track name without tags
 *
 *   returns string  drums, bass, chords, counter, ornament or lead
 */
export function role(ch, program, name) {
  if(ch === 9) return 'drums';
  if(/bass/i.test(name) || (program >= 32 && program < 40)) return 'bass';
  if(/rhythm|chord|strum|comp/i.test(name)) return 'chords';
  if(/melod|lead|solo/i.test(name)) return 'lead';
  if(program >= 8 && program < 16) return 'counter';
  if(program >= 72 && program < 80) return 'ornament';
  if(program >= 16 && program < 24) return 'chords';

  return 'chords';
}

/* base intensity where a role fades in, drums are spread by density */
const ROLE_ON = { bass: 0, chords: 0.1, ornament: 0.35, counter: 0.45, lead: 0.6 };

/* cueSet: builds the layers of a tune.
 *
 *   Song    song  parsed Standard MIDI File, ppq set
 *
 *   returns object  see the file banner
 */
export function cueSet(song) {
  const ppq = song.ppq;
  const layers = [];
  const drums = [];
  let bpm = 120, num = 4, den = 4, last = 0;

  for(const t of song.tracks)
    for(const e of t.events) {
      if(e.meta === 0x51 && e.data.length === 3 && e.tick === 0) bpm = 60000000 / ((e.data[0] << 16) | (e.data[1] << 8) | e.data[2]);
      if(e.meta === 0x58 && e.tick === 0) [num, den] = [e.data[0], 1 << e.data[1]];
    }

  const beatTicks = (ppq * 4) / den;
  const barTicks = beatTicks * num;

  for(const t of song.tracks) {
    const events = [];
    let name = '', program = -1, ch = -1, notes = 0;

    for(const e of t.events) {
      if(e.meta === 0x03) name = String.fromCharCode(...e.data);

      if(!e.bytes || e.bytes[0] >= 0xf0) continue;

      const st = e.bytes[0] & 0xf0;

      if(ch < 0) ch = e.bytes[0] & 15;
      if(st === 0xc0 && program < 0) program = e.bytes[1];
      if(st === 0x90 && e.bytes[2] > 0) notes++;

      events.push({ tick: e.tick, bytes: e.bytes });
    }

    if(!notes) continue;

    last = Math.max(last, t.end);

    const { name: label, tags } = tagged(name);
    const r = tags.role || role(ch, program, label);
    const layer = { name: label, role: r, on: tags.on, ch, program, notes, perBar: 0, events };

    layers.push(layer);

    if(r === 'drums' && tags.on === undefined) drums.push(layer);
  }

  const bars = Math.max(1, Math.ceil(last / barTicks));

  for(const l of layers) {
    l.perBar = l.notes / bars;

    if(l.on === undefined && ROLE_ON[l.role] !== undefined) l.on = ROLE_ON[l.role];
  }

  // drums come in by density, the sparsest first
  drums.sort((a, b) => a.perBar - b.perBar).forEach((l, i, a) => (l.on = a.length > 1 ? 0.2 + (0.3 * i) / (a.length - 1) : 0.25));

  for(const l of layers) l.events.sort((a, b) => a.tick - b.tick);

  return { ppq, bpm, num, den, beatTicks, barTicks, bars, loopTicks: bars * barTicks, layers };
}

/* gain: how far a layer is faded in at an intensity.
 *
 *   number  on         intensity where the layer comes in, 0 is always
 *   number  intensity  0 to 1
 *
 *   returns number  0 to 1, a smoothstep over 0.16 around on
 */
export function gain(on, intensity) {
  if(!(on > 0)) return 1;

  const x = Math.min(1, Math.max(0, (intensity - on + 0.08) / 0.16));

  return x * x * (3 - 2 * x);
}
