/*
 * tasks.js - ready-made pre and post processing for common model kinds.
 *
 * Each preset takes an open Model and a file and returns data, it prints
 * nothing and shows nothing. The settings come from the model's
 * preprocessor_config.json when it has one, else from what the model's
 * input says, else from the ImageNet defaults; every one can be
 * overridden in the options.
 */
import { Tensor } from 'ort';
import { toBlob, load, overlay, plane } from './image.js';
import { loadMono } from './audio.js';
import { trace } from './trace.js';
import { topK, softmax, stats } from './model.js';

const imagenet = { mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225] };

/* image preprocessing settings for a model: layout and size from its first input, mean and std from its config */
export function imageSettings(model, o = {}) {
  const { name, dims } = model.inputs[0];
  const p = model.preprocessor || {};
  const nhwc = dims.length == 4 && dims[3] == 3 && dims[1] != 3;
  const size = o.size ?? (p.size && (p.size.height ? [p.size.width, p.size.height] : p.size.shortest_edge ? p.size.shortest_edge : null)) ?? null;
  const fixed = nhwc ? [dims[2], dims[1]] : [dims[3], dims[2]];

  return {
    name,
    layout: o.layout ?? (nhwc ? 'nhwc' : 'nchw'),
    size: o.size ?? (fixed[0] > 0 && fixed[1] > 0 ? fixed : size ?? 224),
    mean: o.mean ?? p.image_mean ?? imagenet.mean,
    std: o.std ?? p.image_std ?? imagenet.std,
    rgb: o.rgb ?? true,
    scale: o.scale ?? p.rescale_factor ?? 1 / 255
  };
}

/* An image file as the model's first input.
 * @returns {{ feed: Object<string, Tensor>, img: cv.Mat, settings: object }} */
export function imageFeed(model, file, o = {}) {
  const img = typeof file == 'string' ? load(file) : file;
  const s = imageSettings(model, o);
  const { data, dims } = toBlob(img, s);

  return { feed: { [s.name]: new Tensor('float32', data, dims) }, img, settings: s };
}

/* Classify an image.
 * @param {Model} model
 * @param {string} file
 * @param {object} [o]  top (default 5), output (index, default 0), plus image settings
 * @returns {{label: string, index: number, p: number}[]}  p is the softmax probability */
export function classify(model, file, o = {}) {
  const { feed } = imageFeed(model, file, o);
  const { outputs } = model.run(feed);
  const logits = outputs[model.outputs[o.output ?? 0].name].data;
  const prob = softmax(logits);
  const labels = model.labels;

  return topK(prob, o.top ?? 5).map(({ index, value }) => ({ label: labels ? labels[index] : String(index), index, p: value }));
}

/* Segment an image: one channel is a probability map, several channels are classes (argmax).
 * @param {Model} model
 * @param {string} file
 * @param {object} [o]  output (index, default 0), alpha, plus image settings
 * @returns {{ mask: Float32Array, w: number, h: number, channels: number, overlay: cv.Mat, plane: cv.Mat }} */
export function segment(model, file, o = {}) {
  const { feed, img } = imageFeed(model, file, o);
  const { outputs } = model.run(feed);
  const t = outputs[model.outputs[o.output ?? 0].name];
  const d = t.dims;
  const w = d[d.length - 1];
  const h = d[d.length - 2];
  const channels = d.length >= 4 ? d[d.length - 3] : 1;
  const src = t.data;
  let mask = src.slice(0, w * h);

  if(channels > 1) {
    mask = new Float32Array(w * h);

    for(let i = 0; i < w * h; i++) {
      let best = 0;

      for(let c = 1; c < channels; c++) if(src[c * w * h + i] > src[best * w * h + i]) best = c;

      mask[i] = best;
    }
  }

  return { mask, w, h, channels, overlay: overlay(img, mask, w, h, o.alpha), plane: plane(mask, w, h) };
}

/* Classify an audio file: the model takes a waveform [1, samples] or [samples].
 * @param {Model} model
 * @param {string} file
 * @param {object} [o]  rate (default 16000), seconds (default 10, cut for a dynamic input), offset (seconds, default 0, moved back when it is too late for the window), top, output
 * @returns {{label: string, index: number, p: number}[]}  p is the model's own score when every output is in 0..1
 *   (multi-label taggers such as AudioSet ones end in a sigmoid), else the softmax */
export function classifyAudio(model, file, o = {}) {
  const { name, dims } = model.inputs[0];
  const rate = o.rate ?? (model.preprocessor && model.preprocessor.sampling_rate) ?? 16000;
  const { data } = loadMono(file, rate);
  const fixed = dims.find(x => x > 1);
  const len = fixed || Math.round((o.seconds ?? 10) * rate);
  /* an offset past the end moves back so the window still fits */
  const from = Math.max(0, Math.min(Math.round((o.offset ?? 0) * rate), data.length - len));
  let wave = data.subarray(from, fixed ? undefined : from + len);

  if(!wave.length) throw new Error(`${file}: no audio`);

  if(fixed && wave.length != fixed) {
    const cut = new Float32Array(fixed);

    cut.set(wave.subarray(0, fixed));
    wave = cut;
  }

  const { outputs } = model.run({ [name]: new Tensor('float32', wave, dims.length == 1 ? [wave.length] : [1, wave.length]) });
  const logits = outputs[model.outputs[o.output ?? 0].name].data;
  const labels = model.labels;
  const probs = stats(logits).min >= 0 && stats(logits).max <= 1 ? logits : softmax(logits);

  return topK(probs, o.top ?? 5).map(({ index, value }) => ({ label: labels ? labels[index] : String(index), index, p: value }));
}

/* Segment an image and trace the mask into SVG paths at the image's own size.
 * @param {Model} model
 * @param {string} file
 * @param {object} [o]  segment options plus trace options (threshold, epsilon, minArea, smooth, labels)
 * @returns {{ seg: object, traced: object, svg: string }}  svg embeds nothing, pass { href } to svg() for the picture */
export function vectorize(model, file, o = {}) {
  const seg = segment(model, file, o);
  const traced = trace(seg.mask, seg.w, seg.h, { labels: seg.channels > 1, size: [seg.overlay.cols, seg.overlay.rows], ...o });

  return { seg, traced, svg: traced.svg(o) };
}
