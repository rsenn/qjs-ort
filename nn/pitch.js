/*
 * pitch.js - the pitch of a note, pure JS (YIN, de Cheveigne and Kawahara 2002), for places without aubio.
 *
 *   const midi = estimateMidi(x, sampleRate);   // MIDI note as a number, -1 when there is no clear pitch
 *
 * Looks at frames of 2048 samples, every 1024, inside the first `seconds` of x and takes the median of the frames whose
 * dip in the difference function is deep enough (a confident pitch).
 */

const mtom = f => 69 + 12 * Math.log2(f / 440);

/* the pitch of one frame in Hz, 0 when none is clear */
function yinFrame(x, from, n, sr, fMin, fMax, threshold) {
  const half = n >> 1;
  const d = new Float64Array(half);
  const cm = new Float64Array(half);

  /* only the lags up to the lowest pitch are needed */
  const top = Math.min(half - 1, Math.ceil(sr / fMin) + 2);

  for(let tau = 1; tau <= top; tau++) {
    let s = 0;

    for(let i = 0; i < half; i++) {
      const v = x[from + i] - x[from + i + tau];

      s += v * v;
    }

    d[tau] = s;
  }

  let run = 0;

  cm[0] = 1;

  for(let tau = 1; tau <= top; tau++) {
    run += d[tau];
    cm[tau] = run > 0 ? (d[tau] * tau) / run : 1;
  }

  const lo = Math.max(2, Math.floor(sr / fMax)), hi = Math.min(top - 1, Math.ceil(sr / fMin));
  let tau = lo;

  while(tau < hi && cm[tau] >= threshold) tau++;

  if(tau >= hi) return 0;

  while(tau + 1 < hi && cm[tau + 1] < cm[tau]) tau++;

  /* parabolic interpolation around the dip */
  const a = cm[tau - 1], b = cm[tau], c = cm[tau + 1], den = a - 2 * b + c;
  const t = den ? tau + (a - c) / (2 * den) : tau;

  return sr / t;
}

/**
 * @param {Float32Array} x  mono samples
 * @param {number} sr  sample rate
 * @param {{seconds?: number, fMin?: number, fMax?: number, threshold?: number}} [o]
 *   threshold: how deep the dip must be (0.1: a strong second harmonic, as in a low organ note, does not pull the
 *   result an octave up at 0.15); when no frame passes it the search is repeated once at 0.2
 * @returns {number}  MIDI note (not rounded), -1 when no frame had a clear pitch */
export function estimateMidi(x, sr, { seconds = 0.5, fMin = 50, fMax = 2000, threshold = 0.1 } = {}) {
  const n = 2048, hop = 1024, end = Math.min(x.length - n, Math.round(seconds * sr));

  for(const thr of [threshold, 0.2]) {
    const found = [];

    for(let o = 0; o <= end; o += hop) {
      const f = yinFrame(x, o, n, sr, fMin, fMax, thr);

      if(f > 0) found.push(mtom(f));
    }

    if(found.length) {
      found.sort((a, b) => a - b);

      return found[found.length >> 1];
    }
  }

  return -1;
}
