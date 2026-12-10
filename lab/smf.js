/* smf.js: Standard MIDI Files, one Song shape for every client. Pure JS, no
 * imports, so it runs on qjsm, node, bun, deno and in a browser.
 *
 * Canonical source: qjs-sound/lib/smf.js. Other projects copy this file
 * unchanged (diff against the source to check drift), they do not import
 * it by path. A native binding (quickjs-midifile) may later replace
 * parse() and write(); the views below stay JS.
 *
 * ```js
 * const { song, warnings } = parse(bytes);       // lenient, never throws on damage
 * const bytes2 = write(song);                    // exactly what parse() returned
 * const view = channelView(song);                // notes, ccs, progs, bends per track
 * const { events, length } = timeline(song);     // events on a clock in ms
 * ```
 *
 * A Song:
 *
 * ```js
 * { format: 1, ppq: 960,                         // or smpte: { fps: 25, tpf: 40 }
 *   tracks: [ { end: 3840,                       // tick of the end-of-track event
 *               events: [ { tick: 0, bytes: [0x90, 60, 100] },         // channel message
 *                         { tick: 0, bytes: [0xf0, 0x7e, 0x7f, 0xf7] }, // sysex, wire form
 *                         { tick: 0, meta: 0x51, data: Uint8Array } ] } ] } // meta event
 * ```
 *
 *   - channel events and sysex are plain arrays of the wire bytes; a sysex
 *     starts with 0xf0 (or 0xf7 for a continuation) and keeps its 0xf7 end
 *   - meta events keep their raw data (names are bytes, not strings); the
 *     end-of-track event is not an event but `end`
 *   - events are in file order; write() sorts by tick only, stable
 *   - smpte.fps is 24, 25, 29.97 (drop frame, header byte -29) or 30
 */

/* always a plain Uint8Array view: a node Buffer is a subclass whose slice() shares (pooled) memory */
const bytesOf = b => (b instanceof ArrayBuffer ? new Uint8Array(b) : new Uint8Array(b.buffer, b.byteOffset, b.byteLength));
const ascii = (b, p, n) => String.fromCharCode(...b.subarray(p, p + n));
const SMPTE_FPS = { 24: 24, 25: 25, 29: 29.97, 30: 30 };

/* text: bytes of a meta text event as a string; UTF-8 when valid, else
 * Latin-1 (what older files hold).
 *
 *   Uint8Array|number[]  data  the event data
 *
 *   returns string
 */
export function text(data) {
  const b = Uint8Array.from(data);

  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(b);
  } catch(e) {
    let s = '';

    for(let i = 0; i < b.length; i++) s += String.fromCharCode(b[i]);

    return s;
  }
}

/* parse: reads a format 0, 1 or 2 file into a Song.
 *
 * ```js
 * const { song, warnings } = parse(bytes, { strict: true });
 * ```
 *
 *   Uint8Array|ArrayBuffer  bytes         the file
 *   boolean                 opts.strict   throw on the first damage instead
 *                                         of a warning, default false
 *
 *   returns  { song, warnings: string[] }
 *   throws   Error "not a MIDI file" when there is no MThd header (always);
 *            Error with the warning text for any damage when strict
 *
 * Lenient mode keeps what it could read: a truncated track ends where the
 * data does, unknown chunks are skipped, running status carries over meta
 * and sysex events.
 */
export function parse(input, { strict = false } = {}) {
  const b = bytesOf(input);
  const warnings = [];

  if(b.length < 14 || ascii(b, 0, 4) !== 'MThd') throw new Error('not a MIDI file');

  const d = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const format = d.getUint16(8);
  const ntrk = d.getUint16(10);
  const division = d.getUint16(12);
  const song = { format };
  const warn = msg => {
    if(strict) throw new Error(msg);
    warnings.push(msg);
  };

  if(division & 0x8000) {
    const fps = SMPTE_FPS[256 - (division >> 8)];

    if(!fps) warn(`unknown SMPTE frame rate ${256 - (division >> 8)}`);
    song.smpte = { fps: fps || 25, tpf: division & 255 };
  } else song.ppq = division;

  song.tracks = [];

  let p = 8 + d.getUint32(4);

  while(p + 8 <= b.length) {
    const len = d.getUint32(p + 4);

    if(ascii(b, p, 4) !== 'MTrk') {
      /* an unknown chunk is skipped; garbage (a stray byte between tracks) is searched past for the next MTrk */
      if(/^[\x20-\x7e]{4}$/.test(ascii(b, p, 4)) && p + 8 + len <= b.length) p += 8 + len;
      else {
        let n = p + 1;

        while(n + 4 <= b.length && ascii(b, n, 4) !== 'MTrk') n++;
        warn(`garbage before byte ${n}`);
        p = n;
      }

      continue;
    }

    let q = p + 8;
    let end = q + len;

    if(end > b.length) {
      warn(`track ${song.tracks.length} is truncated`);
      end = b.length;
    }

    const tr = parseTrack(b, q, end, song.tracks.length, warn);

    song.tracks.push({ end: tr.end, events: tr.events });
    p = q + len;

    /* a chunk length longer than the track: the next track starts right after its end-of-track event */
    if(tr.pos < end && ascii(b, tr.pos, 4) === 'MTrk') {
      warn(`track ${song.tracks.length - 1}: chunk length ${len} is longer than the track`);
      p = tr.pos;
    }
  }

  if(song.tracks.length !== ntrk) warn(`header says ${ntrk} tracks, file has ${song.tracks.length}`);

  return { song, warnings };
}

function parseTrack(b, q, end, index, warn) {
  const events = [];
  let t = 0;
  let run = 0;
  let last = 0;
  let ended = false;
  const rd = () => {
    let v = 0;
    let c;

    do {
      if(q >= end) throw new Error('truncated');
      c = b[q++];
      v = v * 128 + (c & 127);
    } while(c & 128);

    return v;
  };

  try {
    while(q < end && !ended) {
      t += rd();
      last = t;

      let s = b[q];

      if(s === 0xff) {
        const m = b[q + 1];
        let n;

        q += 2;
        n = rd();
        if(q + n > end) throw new Error('truncated');
        if(m === 0x2f) ended = true;
        else events.push({ tick: t, meta: m, data: b.slice(q, q + n) });
        q += n;
        continue;
      }

      if(s === 0xf0 || s === 0xf7) {
        let n;

        q++;
        n = rd();
        if(q + n > end) throw new Error('truncated');
        events.push({ tick: t, bytes: [s, ...b.subarray(q, q + n)] });
        q += n;
        continue;
      }

      if(s & 0x80) {
        if(s >= 0xf1) {
          warn(`track ${index}: stray system byte 0x${s.toString(16)} at tick ${t}`);
          q++;
          continue;
        }

        run = s;
        q++;
      } else {
        if(!run) {
          warn(`track ${index}: data byte without status at tick ${t}`);
          q++;
          continue;
        }

        s = run;
      }

      const hi = s >> 4;
      const n = hi === 12 || hi === 13 ? 1 : 2;

      if(q + n > end) throw new Error('truncated');
      events.push({ tick: t, bytes: [s, ...b.subarray(q, q + n)] });
      q += n;
    }
  } catch(e) {
    if(e.message !== 'truncated') throw e;
    warn(`track ${index}: event cut off at byte ${q}`);
  }

  return { end: last, events, pos: q };
}

const vlq = n => {
  const out = [n & 127];

  while((n = Math.floor(n / 128))) out.unshift((n & 127) | 128);

  return out;
};
const u32 = n => [(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255];
const u16 = n => [(n >> 8) & 255, n & 255];
const tag = s => [...s].map(c => c.charCodeAt(0));

/* write: serializes a Song, the inverse of parse().
 *
 * ```js
 * const bytes = write({ format: 0, ppq: 480, tracks: [{ end: 0, events }] });
 * ```
 *
 *   object  song  a Song; events keep their order, stable-sorted by tick
 *
 *   returns  Uint8Array, the file
 *   throws   RangeError for a tick that is not a non-negative integer
 *
 * The end-of-track event goes at `end`, or at the last event when that
 * is later. No running status is written, the byte count is the plain one.
 */
export function write(song) {
  const chunks = song.tracks.map(tr => {
    const events = [...tr.events].sort((a, b) => a.tick - b.tick);
    const out = [];
    let t = 0;

    for(const e of events) {
      if(!Number.isInteger(e.tick) || e.tick < 0) throw new RangeError(`bad tick ${e.tick}`);

      out.push(...vlq(e.tick - t));
      t = e.tick;

      if(e.meta !== undefined) {
        out.push(0xff, e.meta, ...vlq(e.data.length));
        for(let i = 0; i < e.data.length; i++) out.push(e.data[i]);
      } else if(e.bytes[0] === 0xf0 || e.bytes[0] === 0xf7) {
        out.push(e.bytes[0], ...vlq(e.bytes.length - 1));
        for(let i = 1; i < e.bytes.length; i++) out.push(e.bytes[i]);
      } else out.push(...e.bytes);
    }

    out.push(...vlq(Math.max(0, (tr.end || 0) - t)), 0xff, 0x2f, 0);

    return { head: [...tag('MTrk'), ...u32(out.length)], out };
  });
  const division = song.smpte ? ((256 - (Object.keys(SMPTE_FPS).find(k => SMPTE_FPS[k] === song.smpte.fps) || 25)) << 8) | song.smpte.tpf : song.ppq;

  const bytes = [...tag('MThd'), ...u32(6), ...u16(song.format), ...u16(chunks.length), ...u16(division)];

  for(const c of chunks) {
    bytes.push(...c.head);
    for(let i = 0; i < c.out.length; i++) bytes.push(c.out[i]);
  }

  return Uint8Array.from(bytes);
}

/* sortEvents: orders events by tick; at one tick note-offs (and note-ons
 * with velocity 0) come first, then everything else, then note-ons, so a repeated note is not cut.
 *
 *   object[]  events  { tick, bytes } or { tick, meta, data }
 *
 *   returns  a new sorted array
 */
export function sortEvents(events) {
  const rank = e => (e.bytes ? ((e.bytes[0] >> 4) === 8 || ((e.bytes[0] >> 4) === 9 && !e.bytes[2]) ? 0 : (e.bytes[0] >> 4) === 9 ? 2 : 1) : 1);

  return [...events].sort((a, b) => a.tick - b.tick || rank(a) - rank(b));
}

/* fromTracks: a format 1 Song from named event lists, the way a
 * sequencer exports a pattern: a tempo track, then one track per entry.
 *
 * ```js
 * write(fromTracks([{ name: 'Acid', events }], { bpm: 116, end: 3840 }));
 * ```
 *
 *   object[]  tracks      { name?, events, meta? } meta: extra meta events
 *   number    opts.ppq    default 960
 *   number    opts.bpm    default 120
 *   number    opts.end    tick every track is closed at, default 0
 *   number    opts.format default 1
 *
 *   returns  a Song
 */
export function fromTracks(tracks, { ppq = 960, bpm = 120, end = 0, format = 1 } = {}) {
  const us = Math.round(60000000 / bpm);
  const name = s => ({ tick: 0, meta: 0x03, data: new TextEncoder().encode(s) });
  const list = [
    { end, events: [name('tempo'), { tick: 0, meta: 0x51, data: Uint8Array.of(us >> 16, (us >> 8) & 255, us & 255) }, { tick: 0, meta: 0x58, data: Uint8Array.of(4, 2, 24, 8) }] },
    ...tracks.map(t => ({ end, events: [name(t.name || 'track'), ...(t.meta || []), ...sortEvents(t.events)] }))
  ];

  return { format, ppq, tracks: list };
}

/* notes: pairs note-ons with note-offs of one track.
 *
 *   object[]  events  { tick, bytes } of one track, in time order
 *
 *   returns  [{ tick, dur, note, vel, ch }] in the order they end
 *
 * Rules: a note-on with velocity 0 is a note-off; a note-off with no open
 * note is ignored; a note-on on an open note replaces it (the earlier one
 * is lost); a note still open at the end is dropped.
 */
export function notes(events) {
  const open = new Map();
  const out = [];

  for(const e of events) {
    if(!e.bytes) continue;

    const [s, n1, n2] = e.bytes;
    const hi = s >> 4;
    const ch = s & 15;
    const key = ch * 128 + n1;

    if(hi === 9 && n2 > 0) open.set(key, { tick: e.tick, vel: n2 });
    else if(hi === 8 || hi === 9) {
      const o = open.get(key);

      if(o) {
        out.push({ tick: o.tick, dur: e.tick - o.tick, note: n1, vel: o.vel, ch });
        open.delete(key);
      }
    }
  }

  return out;
}

const tempoUs = e => (e.meta === 0x51 && e.data.length === 3 ? (e.data[0] << 16) | (e.data[1] << 8) | e.data[2] : 0);

/* channelView: the tracks of a Song as notes and controller lists.
 *
 * ```js
 * const { ppq, bpm, tempos, tracks } = channelView(song);
 * tracks[0].notes[0];     // { tick, dur, note, vel, ch }
 * ```
 *
 *   object  song  a Song
 *
 *   returns  { ppq, bpm, tempos: [{ tick, us }], tracks: [{ name, notes,
 *            ccs: [{ tick, cc, value, ch }], progs?: [{ tick, program, ch }],
 *            bends?: [{ tick, value, ch }], sysex?: [{ tick, data }], end }] }
 *
 * bpm is the first tempo of the file, to 2 decimals, 120 without one.
 * progs, bends and sysex exist only when the track has some; a sysex
 * data is the payload without 0xf0 and the closing 0xf7.
 */
export function channelView(song) {
  const tempos = [];
  const tracks = song.tracks.map(tr => {
    const out = { name: '', notes: notes(tr.events), ccs: [], end: tr.end };
    let named = false;

    for(const e of tr.events) {
      if(e.meta === 0x03 && !named) {
        out.name = text(e.data);
        named = true;
      } else if(e.meta !== undefined) {
        if(tempoUs(e)) tempos.push({ tick: e.tick, us: tempoUs(e) });
      } else if(e.bytes[0] === 0xf0) {
        const d = e.bytes.slice(1);

        if(d[d.length - 1] === 0xf7) d.pop();
        (out.sysex ||= []).push({ tick: e.tick, data: d });
      } else {
        const [s, n1, n2] = e.bytes;
        const hi = s >> 4;
        const ch = s & 15;

        if(hi === 11) out.ccs.push({ tick: e.tick, cc: n1, value: n2, ch });
        else if(hi === 12) (out.progs ||= []).push({ tick: e.tick, program: n1, ch });
        else if(hi === 14) (out.bends ||= []).push({ tick: e.tick, value: n1 | (n2 << 7), ch });
      }
    }

    return out;
  });

  return { ppq: song.ppq, bpm: tempos.length ? Math.round((60000000 / tempos[0].us) * 100) / 100 : 120, tempos, tracks };
}

/* merged: every channel and sysex event of all tracks in one list, to play
 * a file as it stands.
 *
 *   object  song  a Song
 *
 *   returns  { ppq, tempos: [{ tick, us }], events: [{ tick, bytes }] }
 *
 * Equal ticks keep file order (track by track). A sysex is a 0xf0 message
 * with its payload and closing 0xf7; 0xf7 continuations and sysex whose
 * first payload byte is 0x7d (iMUSE, which no synth reads) are left out.
 */
export function merged(song) {
  const tempos = [];
  const events = [];

  for(const tr of song.tracks)
    for(const e of tr.events) {
      if(e.meta !== undefined) {
        if(tempoUs(e)) tempos.push({ tick: e.tick, us: tempoUs(e) });
      } else if(e.bytes[0] === 0xf7 || (e.bytes[0] === 0xf0 && e.bytes[1] === 0x7d)) continue;
      else events.push({ tick: e.tick, bytes: e.bytes });
    }

  events.sort((a, b) => a.tick - b.tick);

  return { ppq: song.ppq, tempos, events };
}

/* tempoMap: where each tempo starts on the clock.
 *
 *   object  song  a Song
 *
 *   returns  [{ tick, us, ms }] sorted by tick, the first at tick 0 (500000
 *            us per quarter when the file sets none); under SMPTE one entry
 *            with us 0 (the clock does not follow tempo)
 */
export function tempoMap(song) {
  if(song.smpte) return [{ tick: 0, us: 0, ms: 0 }];

  const sets = merged(song).tempos.sort((a, b) => a.tick - b.tick);
  const map = [{ tick: 0, us: 500000, ms: 0 }];

  for(const s of sets) {
    const prev = map[map.length - 1];
    const ms = prev.ms + ((s.tick - prev.tick) * prev.us) / song.ppq / 1000;

    if(s.tick === 0) map[0].us = s.us;
    else map.push({ tick: s.tick, us: s.us, ms });
  }

  return map;
}

/* ticksToMs: a tick on the clock in milliseconds.
 *
 *   object  song  a Song
 *   number  tick
 *
 *   returns  number; under SMPTE tick * 1000 / (fps * tpf)
 */
export function ticksToMs(song, tick, map = tempoMap(song)) {
  if(song.smpte) return (tick * 1000) / (song.smpte.fps * song.smpte.tpf);

  let i = map.length - 1;

  while(i > 0 && map[i].tick > tick) i--;

  return map[i].ms + ((tick - map[i].tick) * map[i].us) / song.ppq / 1000;
}

/* msToTicks: the tick at a time in milliseconds, the inverse of ticksToMs
 * (not rounded).
 *
 *   object  song
 *   number  ms
 *
 *   returns  number
 */
export function msToTicks(song, ms, map = tempoMap(song)) {
  if(song.smpte) return (ms * song.smpte.fps * song.smpte.tpf) / 1000;

  let i = map.length - 1;

  while(i > 0 && map[i].ms > ms) i--;

  return map[i].tick + ((ms - map[i].ms) * 1000 * song.ppq) / map[i].us;
}

/* timeline: merged() events on a clock in milliseconds.
 *
 * ```js
 * const { events, length } = timeline(song);   // events: [{ ms, bytes }]
 * ```
 *
 *   object  song  a Song
 *
 *   returns  { events, length } with length the ms of the last event
 */
export function timeline(song) {
  const map = tempoMap(song);
  const events = merged(song).events.map(e => ({ ms: ticksToMs(song, e.tick, map), bytes: e.bytes }));

  return { events, length: events.length ? events[events.length - 1].ms : 0 };
}

/* songInfo: the structure of a Song, the tempo map and the signatures.
 *
 *   object  song  a Song
 *
 *   returns  { format, ppq|smpte, length, names: string[],
 *            tempos: [{ tick, us, bpm }],
 *            timeSignatures: [{ tick, num, den, clocks, thirtyseconds }],
 *            keySignatures: [{ tick, sf, minor }] }
 *
 * length is the last tick of any track; den is the real denominator (4,
 * not the power-of-two byte 2); sf counts sharps, negative for flats.
 */
export function songInfo(song) {
  const info = { format: song.format, length: 0, names: [], tempos: [], timeSignatures: [], keySignatures: [] };

  if(song.smpte) info.smpte = song.smpte;
  else info.ppq = song.ppq;

  for(const tr of song.tracks) {
    let named = false;

    info.length = Math.max(info.length, tr.end);

    for(const e of tr.events) {
      if(e.meta === 0x03 && !named) {
        info.names.push(text(e.data));
        named = true;
      } else if(tempoUs(e)) info.tempos.push({ tick: e.tick, us: tempoUs(e), bpm: 60000000 / tempoUs(e) });
      else if(e.meta === 0x58 && e.data.length >= 4) info.timeSignatures.push({ tick: e.tick, num: e.data[0], den: 2 ** e.data[1], clocks: e.data[2], thirtyseconds: e.data[3] });
      else if(e.meta === 0x59 && e.data.length >= 2) info.keySignatures.push({ tick: e.tick, sf: (e.data[0] << 24) >> 24, minor: e.data[1] === 1 });
    }
    if(!named) info.names.push('');
  }

  for(const k of ['tempos', 'timeSignatures', 'keySignatures']) info[k].sort((a, b) => a.tick - b.tick);

  return info;
}
