/*
 * glassloom-organ.js - the B3 organ voice of glassloom, rendered offline through Web Audio.
 *
 * render(values, midi, spec) -> Promise of a Float32Array, deterministic: the same values and note give the
 * same samples. values are in real units (glassloom-organ.json, denormalised by params.js). One note of the
 * protocol: key down for the gate, the rest of the duration is the tail.
 *
 * The voice is glassloom's own code, imported, not copied: app/synth/keys.js of the checkout in
 * GLASSLOOM_SYNTH (a directory), else ~/Sources/glassloom/app/synth. The spec records the commit it was made
 * against. Each note gets a fresh OfflineAudioContext: labsound's on qjsm, the page's own in a browser.
 * `single: true` makes every note one note: without it the voice builds a triad below MIDI 66 (its chord split).
 */
/* qjsm has 'std'; a page has none and the voice is served at GLASSLOOM_SYNTH (default /glassloom/app/synth) */
const std = await import('std').catch(() => null);

let voice = null;
let Offline = null;

async function load() {
  if(voice) return;

  const dir = std ? (std.getenv('GLASSLOOM_SYNTH') ?? `${std.getenv('HOME') ?? ''}/Sources/glassloom/app/synth`) : (globalThis.GLASSLOOM_SYNTH ?? '/glassloom/app/synth');

  voice = await import(`${dir}/keys.js`);
  Offline = globalThis.OfflineAudioContext ?? (await import('labsound')).OfflineAudioContext;
}

export async function render(v, midi, spec) {
  const sr = spec.sampleRate, p = spec.protocol;
  const N = Math.round(p.duration * sr);

  await load();

  const ctx = new Offline(1, N, sr);
  const settings = {
    single: true,
    bars: [0, 1, 2, 3, 4].map(i => v[`bar${i}`]),
    cents: [0, 1, 2, 3, 4].map(i => v[`cents${i}`]),
    clickLevel: v.clickLevel,
    clickDecay: v.clickDecay,
    attack: v.attack,
    release: v.release,
    level: v.level,
    drive: v.drive,
    bright: v.bright,
    leslieRate: v.leslieRate,
    leslieDepth: v.leslieDepth
  };
  const organ = voice.makeVoice(ctx, 'organ', settings);

  organ.out.connect(ctx.destination);
  /* the voice holds a note for dur * 1.1 */
  organ.play(midi, 0, p.gate / 1.1, p.velocity, false);

  const out = Float32Array.from((await ctx.startRendering()).getChannelData(0));

  for(const x of out) if(!Number.isFinite(x)) throw new Error('glassloom-organ: non-finite sample');

  return out;
}
