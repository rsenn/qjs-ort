/* player.js: plays a cue set as a stream of timed MIDI events.
 *
 * Pure JS, no imports, no audio. The caller advances it by a time step
 * and sends the events to a synth, so one clock serves any backend.
 *
 * ```js
 * const p = new Player(cue);
 * p.setTarget({ intensity: 0.7, bpm: 118 });
 * for(const { ms, bytes } of p.advance(20)) synth.send(bytes);
 * ```
 *
 * Rules the player keeps:
 *
 *   - layers switch on bar lines: the gain of a bar is fixed when the bar
 *     starts and fades linearly from the previous one across the bar
 *   - tempo changes on beat lines, by at most maxStep bpm per beat
 *   - a layer that is faded out gets note-offs at the bar line, so no
 *     note hangs
 *   - the result does not depend on how the time is cut into advance calls
 */

import { gain } from './cueset.js';

const MIN_GAIN = 0.06;

export class Player {
  constructor(cue, { maxStep = 1.5 } = {}) {
    this.cue = cue;
    this.maxStep = maxStep;
    this.bpm = cue.bpm;
    this.target = { intensity: 0, bpm: cue.bpm };
    this.ptr = cue.layers.map(() => 0);
    this.gains = cue.layers.map(() => 0);
    this.prev = cue.layers.map(() => 0);
    this.active = new Map(); // key to the number of note-ons not yet closed
    this.tick = 0; // start of the current beat, in the loop
    this.abs = 0; // start of the current beat, in ms
    this.elapsed = 0; // ms played in the current beat
    this.beatMs = 0;
    this.begun = false;
    this.first = true;
  }

  /* setTarget: tells where intensity and tempo should go.
   *
   *   object  t  { intensity 0 to 1, bpm }, either may be left out
   */
  setTarget(t) {
    if(t.intensity !== undefined) this.target.intensity = t.intensity;
    if(t.bpm !== undefined) this.target.bpm = t.bpm;
  }

  /* position: where the player is.
   *
   *   returns object  { bar, beat, bpm, gains }, bar and beat from 0
   */
  position() {
    const { barTicks, beatTicks } = this.cue;

    return { bar: Math.floor(this.tick / barTicks), beat: (this.tick % barTicks) / beatTicks, bpm: this.bpm, gains: this.gains.slice() };
  }

  /* beginBeat: applies the targets at the start of a beat. */
  beginBeat(out) {
    const { barTicks, beatTicks, ppq, layers } = this.cue;
    const d = this.target.bpm - this.bpm;

    this.bpm += Math.max(-this.maxStep, Math.min(this.maxStep, d));
    this.msPerTick = 60000 / (this.bpm * ppq);
    this.beatMs = beatTicks * this.msPerTick;

    if(this.tick % barTicks === 0) {
      this.prev = this.first ? layers.map((l) => gain(l.on, this.target.intensity)) : this.gains;
      this.gains = layers.map((l) => gain(l.on, this.target.intensity));
      this.first = false;

      for(const [k, n] of [...this.active])
        if(this.gains[k >> 11] < MIN_GAIN) {
          for(let j = 0; j < n; j++) out.push({ ms: this.abs, bytes: [0x80 | ((k >> 7) & 15), k & 127, 0] });

          this.active.delete(k);
        }
    }

    this.begun = true;
  }

  /* emit: sends the events of the beat that fall before elapsed. */
  emit(out) {
    const { barTicks, beatTicks, layers } = this.cue;
    const end = this.tick + beatTicks;
    const batch = [];

    layers.forEach((l, i) => {
      const ev = l.events;

      while(this.ptr[i] < ev.length && ev[this.ptr[i]].tick < end) {
        const e = ev[this.ptr[i]];
        const off = (e.tick - this.tick) * this.msPerTick;

        if(off >= this.elapsed) break;

        this.ptr[i]++;

        const st = e.bytes[0] & 0xf0;
        const key = (i << 11) | ((e.bytes[0] & 15) << 7) | (e.bytes[1] & 127);
        const ms = this.abs + off;

        if(st === 0x90 && e.bytes[2] > 0) {
          const f = (e.tick % barTicks) / barTicks;
          const g = this.prev[i] + (this.gains[i] - this.prev[i]) * f;
          const v = Math.round(e.bytes[2] * g);

          if(g >= MIN_GAIN && v >= 1) {
            this.active.set(key, (this.active.get(key) || 0) + 1);
            batch.push({ ms, bytes: [e.bytes[0], e.bytes[1], v] });
          }
        } else if(st === 0x80 || st === 0x90) {
          const n = this.active.get(key) || 0;

          if(n) {
            if(n > 1) this.active.set(key, n - 1);
            else this.active.delete(key);

            batch.push({ ms, bytes: e.bytes.slice() });
          }
        } else batch.push({ ms, bytes: e.bytes.slice() });
      }
    });

    batch.sort((a, b) => a.ms - b.ms);
    out.push(...batch);
  }

  /* advance: plays ms milliseconds.
   *
   *   number  ms  time to play
   *
   *   returns { ms, bytes }[]  ms counts from the start of playing
   */
  advance(ms) {
    const { beatTicks, loopTicks } = this.cue;
    const out = [];
    let left = ms;

    for(;;) {
      if(!this.begun) {
        if(left <= 0) break;

        this.beginBeat(out);
      }

      const room = this.beatMs - this.elapsed;

      if(left >= room) {
        this.elapsed = this.beatMs;
        left -= room;
      } else {
        this.elapsed += left;
        left = 0;
      }

      this.emit(out);

      if(this.elapsed < this.beatMs) break;

      this.abs += this.beatMs;
      this.tick += beatTicks;
      this.elapsed = 0;
      this.begun = false;

      if(this.tick >= loopTicks) {
        this.tick = 0;
        this.ptr.fill(0);

        for(const [k, n] of this.active)
          for(let j = 0; j < n; j++) out.push({ ms: this.abs, bytes: [0x80 | ((k >> 7) & 15), k & 127, 0] });

        this.active.clear();
      }
    }

    return out;
  }

  /* allOff: note-offs for everything that sounds, and forgets it.
   *
   *   returns { ms, bytes }[]  at the current time
   */
  allOff() {
    const out = [];

    for(const [k, n] of this.active)
      for(let j = 0; j < n; j++) out.push({ ms: this.abs + this.elapsed, bytes: [0x80 | ((k >> 7) & 15), k & 127, 0] });

    this.active.clear();

    return out;
  }
}
