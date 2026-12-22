/* director.js: turns the game state into an intensity and a tempo.
 *
 * This is the rule baseline. A trained net replaces step() later and
 * keeps the same input and output, so the player and the tunes stay as
 * they are.
 *
 * ```js
 * const d = new Director(cue);
 * p.setTarget(d.step({ scene: 'race', rpm: 0.6, danger: 0.2 }));
 * ```
 *
 * State, every field 0 to 1 and optional:
 *
 * ```
 * scene     'race' | 'workshop' | anything else
 * rpm       engine speed over the red line (race)
 * speed     road speed over the top speed (race)
 * danger    hill crest, red zone, a close call (race)
 * activity  tools running, welding, cutting (workshop)
 * dialogue  1 while someone talks, the music steps back
 * event     'failure' | 'finish' | undefined, the call of the moment
 * ```
 */

const clamp = (x, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, x));

export class Director {
  /* cue: the cue set, its bpm is the centre of the tempo range.
   * range: tempo factors, [slowest, fastest]. */
  constructor(cue, { range = [0.88, 1.2], up = 0.12, down = 0.05 } = {}) {
    this.cue = cue;
    this.range = range;
    this.up = up;
    this.down = down;
    this.intensity = 0;
    this.factor = 1;
  }

  /* want: the intensity and tempo factor the state asks for, unsmoothed.
   *
   *   object  s  the state
   *
   *   returns { intensity, factor }
   */
  want(s) {
    let i = 0.3, f = 1;

    if(s.scene === 'race') {
      i = 0.25 + 0.5 * (s.rpm || 0) + 0.15 * (s.speed || 0) + 0.3 * (s.danger || 0);
      f = 0.92 + 0.28 * (s.rpm || 0);
    } else if(s.scene === 'workshop') {
      i = 0.1 + 0.55 * (s.activity || 0);
      f = 0.96 + 0.1 * (s.activity || 0);
    } else if(s.intensity !== undefined) i = s.intensity;

    if(s.dialogue) i = Math.min(i, 0.15);
    if(s.event === 'failure') [i, f] = [0.05, this.range[0]];
    if(s.event === 'finish') [i, f] = [1, this.range[1]];

    return { intensity: clamp(i), factor: clamp(f, this.range[0], this.range[1]) };
  }

  /* step: one beat of smoothing towards what the state asks for.
   *
   *   object  s  the state
   *
   *   returns { intensity, bpm }  for Player.setTarget
   */
  step(s) {
    const w = this.want(s);
    const k = w.intensity > this.intensity ? this.up : this.down;

    this.intensity += (w.intensity - this.intensity) * k;
    this.factor += (w.factor - this.factor) * 0.2;

    return { intensity: this.intensity, bpm: this.cue.bpm * this.factor };
  }
}
