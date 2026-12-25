/* pcm.js: audio files as float channels, through ffmpeg. Quickjs only (os, std).
 *
 * ffmpeg reads what libsndfile does not (m4a, webm, mp4). It resamples with
 * soxr, which librosa uses too: the piano model hears the difference
 */
import * as os from 'os';
import * as std from 'std';

/* run: runs a program, stdio inherited.
 *
 *   string[]  argv
 *
 *   throws  Error when it cannot be run or exits non-zero
 */
export function run(argv) {
  let status;

  if((status = os.exec(argv)) !== 0) throw new Error(`${argv[0]} failed with status ${status}`);
}

/* channelCount: of the first audio stream */
function channelCount(file) {
  const p = std.popen(`ffprobe -v error -select_streams a:0 -show_entries stream=channels -of csv=p=0 -- '${file.replace(/'/g, "'\\''")}'`, 'r');
  const n = parseInt(p.readAsString(), 10);

  p.close();

  if(!(n > 0)) throw new Error(`${file}: no audio stream`);

  return n;
}

/* decode: the samples of an audio or video file.
 *
 *   string  file
 *   number  rate      resample to this rate
 *   number  channels  1 is the mean of the input channels, as librosa does it
 *                     (ffmpeg's own mix is 3 dB louder), 2 duplicates mono
 *
 *   returns  Float32Array[channels]
 */
export function decode(file, rate, channels) {
  const raw = `${std.getenv('TMPDIR') || '/tmp'}/qjs-ort-pcm-${Date.now()}-${Math.floor(Math.random() * 1e9)}.f32`;
  const source = channelCount(file);
  /* ffmpeg only mixes down more than 2 channels for a stereo result */
  const read = channels == 1 || source == 1 ? source : channels;
  let f, data, size;

  try {
    run(['ffmpeg', '-v', 'error', '-y', '-i', file, '-af', 'aresample=resampler=soxr', '-f', 'f32le', '-ac', `${read}`, '-ar', `${rate}`, raw]);

    if(!(f = std.open(raw, 'rb'))) throw new Error(`${raw}: cannot open`);

    f.seek(0, std.SEEK_END);
    size = f.tell();
    f.seek(0, std.SEEK_SET);
    data = new Float32Array(size / 4);
    f.read(data.buffer, 0, size);
    f.close();
  } finally {
    os.remove(raw);
  }

  const n = data.length / read;

  return Array.from({ length: channels }, (_, c) => {
    const out = new Float32Array(n);

    if(channels == 1) {
      for(let i = 0; i < n; i++) {
        let sum = 0;

        for(let k = 0; k < read; k++) sum += data[i * read + k];

        out[i] = sum / read;
      }
    } else {
      for(let i = 0; i < n; i++) out[i] = data[i * read + (c % read)];
    }

    return out;
  });
}

/* writeWav: a 16 bit PCM WAV file, samples outside [-1, 1] are clipped.
 *
 *   string          file
 *   Float32Array[]  channels  same length each
 *   number          rate
 */
export function writeWav(file, channels, rate) {
  const nc = channels.length, n = channels[0].length, bytes = n * nc * 2;
  const head = new DataView(new ArrayBuffer(44));
  const pcm = new Int16Array(n * nc);
  const tag = (at, s) => {
    for(let i = 0; i < 4; i++) head.setUint8(at + i, s.charCodeAt(i));
  };
  let f;

  tag(0, 'RIFF');
  head.setUint32(4, 36 + bytes, true);
  tag(8, 'WAVE');
  tag(12, 'fmt ');
  head.setUint32(16, 16, true);
  head.setUint16(20, 1, true);
  head.setUint16(22, nc, true);
  head.setUint32(24, rate, true);
  head.setUint32(28, rate * nc * 2, true);
  head.setUint16(32, nc * 2, true);
  head.setUint16(34, 16, true);
  tag(36, 'data');
  head.setUint32(40, bytes, true);

  for(let c = 0; c < nc; c++)
    for(let i = 0; i < n; i++) pcm[i * nc + c] = Math.max(-32768, Math.min(32767, Math.round(channels[c][i] * 32768)));

  if(!(f = std.open(file, 'wb'))) throw new Error(`${file}: cannot write`);

  f.write(head.buffer, 0, 44);
  f.write(pcm.buffer, 0, bytes);
  f.close();
}
