// audio-test.js - lab/audio.js: write, read the header, convert (needs sndfile and samplerate)

import { saveWav, loadMono, info, convert } from '../lab/audio.js';
import fs from 'fs';

let failed = 0;
const check = (name, ok) => {
  console.log(ok ? 'ok  ' : 'FAIL', name);
  if(!ok) failed++;
};
const dir = 'out/lab/audio-test';

fs.mkdirSync(dir, { recursive: true });

const tone = new Float32Array(44100);

for(let i = 0; i < tone.length; i++) tone[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / 44100);

saveWav(`${dir}/a.wav`, tone, 44100);

const i = info(`${dir}/a.wav`);
check('info: WAV PCM_16 mono 44100, 1 s', i.container == 'WAV' && i.subtype == 'PCM_16' && i.channels == 1 && i.rate == 44100 && i.seconds == 1);

const r = convert(`${dir}/a.wav`, `${dir}/b.flac`, { rate: 16000, seconds: 0.5 });
check('convert: 8000 frames at 16000 Hz', r.rate == 16000 && Math.abs(r.frames - 8000) <= 2);
check('flac header', info(`${dir}/b.flac`).container == 'FLAC');

const back = loadMono(`${dir}/b.flac`);
let peak = 0;

for(const v of back.data) peak = Math.max(peak, Math.abs(v));

check('samples survive: peak near 0.5', Math.abs(peak - 0.5) < 0.05);
check('loadMono resamples', loadMono(`${dir}/a.wav`, 22050).data.length == 22050);

let threw = false;

try {
  convert(`${dir}/a.wav`, `${dir}/x.mp9`);
} catch(e) {
  threw = true;
}

check('unknown extension throws', threw);

console.log(failed ? `${failed} failed` : 'all passed');
process.exit(failed ? 1 : 0);
