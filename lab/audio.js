/*
 * audio.js - load and save audio for the lab (sndfile and samplerate, quickjs only).
 */
import * as snd from "sndfile";
import { SndFile, SFM_READ, SFM_WRITE, SF_FORMAT_WAV, SF_FORMAT_PCM_16 } from "sndfile";
import { SampleRateConverter, SRC_SINC_BEST_QUALITY } from "samplerate";

/* @param {string} file  any format libsndfile reads
 * @param {number} [sr]  resample to this rate, default: keep the file's
 * @param {{ offset: number, seconds: number }} [win]  read only this window (seconds of the file): a long file is not
 *   decoded and resampled whole; an offset past the end moves back so the window still fits
 * @returns {{ data: Float32Array, rate: number }}  mono, mixed down */
export function loadMono(file, sr, win) {
  const f = new SndFile(file, SFM_READ);
  const { channels, samplerate, frames } = f;
  let first = 0;
  let count = frames;

  if(win && f.seekable) {
    count = Math.min(frames, Math.round(win.seconds * samplerate));
    first = Math.max(0, Math.min(Math.round(win.offset * samplerate), frames - count));
    f.seek(first, 0);
  }

  const raw = new Float32Array(count * channels);
  const got = f.read(raw, count);
  let mono = new Float32Array(got);

  f.close();

  for(let i = 0; i < got; i++) {
    let s = 0;

    for(let c = 0; c < channels; c++) s += raw[i * channels + c];

    mono[i] = s / channels;
  }

  if(sr && samplerate != sr) mono = SampleRateConverter.simple(mono, sr / samplerate, SRC_SINC_BEST_QUALITY, 1);

  return { data: mono, rate: sr || samplerate };
}

/* @param {string} file  written as 16 bit WAV
 * @param {Float32Array} data  mono
 * @param {number} rate
 * @returns {string} file */
export function saveWav(file, data, rate) {
  const w = new SndFile(file, SFM_WRITE, { samplerate: rate, channels: 1, format: SF_FORMAT_WAV | SF_FORMAT_PCM_16 });

  w.write(data, data.length);
  w.close();

  return file;
}

/* container and sample format names of a libsndfile format word */
function formatNames(format) {
  const name = (mask, prefix) => {
    for(const k in snd) if(k.startsWith("SF_FORMAT_") && !/MASK$/.test(k) && snd[k] == (format & mask) && (prefix(k) || false)) return k.slice(10);
  };
  const types = new Set([
    "WAV",
    "AIFF",
    "AU",
    "RAW",
    "PAF",
    "SVX",
    "NIST",
    "VOC",
    "IRCAM",
    "W64",
    "MAT4",
    "MAT5",
    "PVF",
    "XI",
    "HTK",
    "SDS",
    "AVR",
    "WAVEX",
    "SD2",
    "FLAC",
    "CAF",
    "WVE",
    "OGG",
    "MPC2K",
    "RF64",
  ]);

  return {
    container: name(snd.SF_FORMAT_TYPEMASK, k => types.has(k.slice(10))),
    subtype: name(snd.SF_FORMAT_SUBMASK, k => !types.has(k.slice(10))),
  };
}

/* Header of a sound file.
 * @param {string} file
 * @returns {{ file: string, container: string, subtype: string, channels: number, rate: number, frames: number, seconds: number }} */
export function info(file) {
  const f = new SndFile(file, SFM_READ);
  const { channels, samplerate, frames, format } = f;

  f.close();

  return { file, ...formatNames(format), channels, rate: samplerate, frames, seconds: frames / samplerate };
}

const byExt = {
  wav: () => snd.SF_FORMAT_WAV | snd.SF_FORMAT_PCM_16,
  flac: () => snd.SF_FORMAT_FLAC | snd.SF_FORMAT_PCM_16,
  ogg: () => snd.SF_FORMAT_OGG | snd.SF_FORMAT_VORBIS,
  opus: () => snd.SF_FORMAT_OGG | snd.SF_FORMAT_OPUS,
  aiff: () => snd.SF_FORMAT_AIFF | snd.SF_FORMAT_PCM_16,
  aif: () => snd.SF_FORMAT_AIFF | snd.SF_FORMAT_PCM_16,
  w64: () => snd.SF_FORMAT_W64 | snd.SF_FORMAT_PCM_16,
  caf: () => snd.SF_FORMAT_CAF | snd.SF_FORMAT_PCM_16,
};

/**
 * Read a sound file, change it, write another one; the output format follows the extension
 * (wav, flac, ogg, opus, aiff, w64, caf).
 * @param {string} input
 * @param {string} output
 * @param {object} [o]
 * @param {number} [o.rate]     resample to this rate
 * @param {boolean} [o.mono]    mix the channels down
 * @param {number} [o.from]     start, seconds of the input
 * @param {number} [o.seconds]  length, seconds of the input
 * @param {boolean} [o.float]   32 bit float samples (wav, aiff, w64, caf)
 * @returns {{ file: string, channels: number, rate: number, frames: number, seconds: number }} */
export function convert(input, output, o = {}) {
  const f = new SndFile(input, SFM_READ);
  const { channels, samplerate, frames } = f;
  const raw = new Float32Array(frames * channels);
  const got = f.read(raw, frames);

  f.close();

  const ext = output.replace(/^.*\./, "").toLowerCase();

  if(!byExt[ext]) throw new Error(`${output}: unknown extension, use ${Object.keys(byExt).join(", ")}`);

  const from = Math.min(got, Math.round((o.from ?? 0) * samplerate));
  const to = o.seconds === undefined ? got : Math.min(got, from + Math.round(o.seconds * samplerate));
  let data = raw.subarray(from * channels, to * channels);
  let ch = channels;
  let rate = samplerate;

  if(o.mono && ch > 1) {
    const mono = new Float32Array(data.length / ch);

    for(let i = 0; i < mono.length; i++) {
      let sum = 0;

      for(let c = 0; c < ch; c++) sum += data[i * ch + c];

      mono[i] = sum / ch;
    }

    data = mono;
    ch = 1;
  }

  if(o.rate && o.rate != rate) {
    data = SampleRateConverter.simple(data, o.rate / rate, SRC_SINC_BEST_QUALITY, ch);
    rate = o.rate;
  }

  let format = byExt[ext]();

  if(o.float && (format & snd.SF_FORMAT_TYPEMASK) != snd.SF_FORMAT_OGG && (format & snd.SF_FORMAT_TYPEMASK) != snd.SF_FORMAT_FLAC) format = (format & snd.SF_FORMAT_TYPEMASK) | snd.SF_FORMAT_FLOAT;

  const w = new SndFile(output, SFM_WRITE, { samplerate: rate, channels: ch, format });
  const n = data.length / ch;

  w.write(data, n);
  w.close();

  return { file: output, channels: ch, rate, frames: n, seconds: n / rate };
}
