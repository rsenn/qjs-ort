// glassloom-organ-test.js - glassloom's organ voice renders offline, deterministically, and the spec defaults are the voice's own sound
import * as std from 'std';
import { loadRenderer } from '../nn/synths/synth.js';
import { sampleLabels, denormalize, rng } from '../nn/synths/params.js';

let fails = 0;
const ok = (name, cond, extra = '') => {
  if(!cond) fails++;
  console.log(`${cond ? 'ok  ' : 'FAIL'} ${name} ${extra}`);
};

const spec = JSON.parse(std.loadFile(new URL('../nn/synths/glassloom-organ.json', import.meta.url).pathname));
const render = await loadRenderer(spec);
const same = (a, b) => a.length == b.length && a.every((v, i) => v === b[i]);
const N = Math.round(spec.protocol.duration * spec.sampleRate);

ok('spec names its renderer', spec.renderer == 'glassloom-organ.js');
ok('19 parameters, all floats', spec.params.length == 19 && spec.params.every(p => p.type == 'float'));
ok('every off name is a parameter', Object.keys(spec.off).every(n => spec.params.some(p => p.name == n)));
ok('the spec records the glassloom version', typeof spec.source.commit == 'string' && spec.source.commit.length > 6);

const lab = sampleLabels(spec, rng(5)), v = denormalize(spec, lab);
const a = await render(v, 72, spec);

for(let i = 0; i < 300; i++) await render(denormalize(spec, sampleLabels(spec, rng(100 + i))), spec.protocol.midiMin + (i % 25), spec);

const b = await render(v, 72, spec);

ok('protocol length', a.length == N, `${a.length}`);
ok('finite and not silent', a.every(Number.isFinite) && a.some(x => Math.abs(x) > 1e-3));
ok('deterministic after 300 other renders', same(a, b));
ok('another note differs', !same(a, await render(v, 73, spec)));

// the voice's own defaults, as parameters, give the voice's own sound
const dflt = { bar0: 0.7, bar1: 1, bar2: 0.8, bar3: 0.55, bar4: 0.3, cents0: 0, cents1: 0, cents2: 0, cents3: 0, cents4: 0, clickLevel: 0.5, clickDecay: 0.025,
  attack: 0.004, release: 0.03, level: 0.6, drive: 0.55, bright: 0.5, leslieRate: 1.5 + 0.6 * 6, leslieDepth: 5 + 0.6 * 9 };
const mine = await render(dflt, 72, spec);
const { OfflineAudioContext } = await import('labsound');
const keys = await import(`${std.getenv('GLASSLOOM_SYNTH') ?? `${std.getenv('HOME')}/Sources/glassloom/app/synth`}/keys.js`);
const ctx = new OfflineAudioContext(1, N, spec.sampleRate);
const plainVoice = keys.makeVoice(ctx, 'organ');

plainVoice.out.connect(ctx.destination);
plainVoice.play(72, 0, spec.protocol.gate / 1.1, 1, false);

const plain = (await ctx.startRendering()).getChannelData(0);
let d = 0, pk = 0;

for(let i = 0; i < N; i++) {
  d = Math.max(d, Math.abs(mine[i] - plain[i]));
  pk = Math.max(pk, Math.abs(plain[i]));
}

// below the chord split the render is one note: the voice's own single setting, not a triad
const low = await render(dflt, 52, spec);
const lowCtx = new OfflineAudioContext(1, N, spec.sampleRate), lowVoice = keys.makeVoice(lowCtx, 'organ', { single: true });

lowVoice.out.connect(lowCtx.destination);
lowVoice.play(52, 0, spec.protocol.gate / 1.1, 1, false);

const lowRef = (await lowCtx.startRendering()).getChannelData(0);

ok('below MIDI 66 one note, as the voice with single', low.every((x, i) => x === lowRef[i]) && low.some(x => Math.abs(x) > 1e-3));

ok('plain voice is not silent', pk > 0.05, `peak ${pk.toFixed(3)}`);
ok('default parameters match the voice', d < 0.01 * pk, `max difference ${d.toExponential(2)} of peak ${pk.toFixed(3)}`);
ok('a drawbar changes the sound', !same(mine, await render({ ...dflt, bar2: 0 }, 72, spec)));
const rms = (x, from) => Math.sqrt(x.slice(from).reduce((t, y) => t + y * y, 0) / (x.length - from));
const from = Math.round(0.4 * spec.sampleRate), short = rms(mine, from), long = rms(await render({ ...dflt, release: 0.2 }, 72, spec), from);

ok('release changes the tail', long > 2 * short, `${long.toExponential(2)} against ${short.toExponential(2)}`);

if(fails) throw new Error(`${fails} failed`);
console.log('ok');
