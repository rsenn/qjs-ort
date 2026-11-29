/*
 * image.js - load, save, show and convert images for the lab (OpenCV, quickjs only).
 *
 * Images are cv.Mat in BGR, 8 bit, as imread returns them. show() writes a
 * PNG into the lab cache and opens it with the desktop viewer, so it works
 * from the REPL without a window system binding.
 */
import * as cv from 'opencv';
import fs from 'fs';
import path from 'path';
import process from 'process';
import { execSync } from 'child_process';

export const cacheDir = process.env.LAB_OUT || 'out/lab';

let shown = 0;

/* @param {string} file
 * @returns {cv.Mat}  BGR, throws when the file is not an image */
export function load(file) {
  const img = cv.imread(file);

  if(!img || img.empty()) throw new Error(`${file}: not an image`);

  return img;
}

/* @param {cv.Mat} img
 * @param {string} file  extension picks the format (.png, .jpg, .webp)
 * @returns {string} file */
export function save(img, file) {
  fs.mkdirSync(path.dirname(file) || '.', { recursive: true });
  cv.imwrite(file, img);

  return file;
}

/* Write an image to the cache and open it in the viewer ($LAB_VIEWER, default xdg-open).
 * @param {cv.Mat} img
 * @param {string} [name]  file name stem, default show-N
 * @returns {string}  the PNG path */
export function show(img, name = `show-${++shown}`) {
  const file = save(img, path.join(cacheDir, `${name}.png`));
  const viewer = process.env.LAB_VIEWER || 'xdg-open';

  try {
    execSync(`setsid ${viewer} '${file.replace(/'/g, "'\\''")}' >/dev/null 2>&1 &`);
  } catch(e) {}

  return file;
}

/* min and max of a typed array
 * @param {ArrayLike<number>} a
 * @returns {{min: number, max: number}} */
export function range(a) {
  let min = Infinity,
    max = -Infinity;

  for(let i = 0; i < a.length; i++) {
    if(a[i] < min) min = a[i];
    if(a[i] > max) max = a[i];
  }

  return { min, max };
}

/* A float plane as an 8 bit image, scaled min..max to 0..255, optionally colour mapped.
 * @param {Float32Array|Float64Array} data  w * h values
 * @param {number} w
 * @param {number} h
 * @param {number|null} [cmap]  cv.COLORMAP_*, null for grey, default COLORMAP_VIRIDIS
 * @returns {cv.Mat} */
export function plane(data, w, h, cmap = cv.COLORMAP_VIRIDIS) {
  const { min, max } = range(data);
  const k = 255 / Math.max(max - min, 1e-9);
  const bytes = new Uint8Array(w * h);
  const grey = new cv.Mat(h, w, cv.CV_8UC1);

  for(let i = 0; i < bytes.length; i++) bytes[i] = Math.round((data[i] - min) * k);

  grey.data.set(bytes);

  if(cmap === null) return grey;

  const out = new cv.Mat();

  cv.applyColorMap(grey, out, cmap);

  return out;
}

/* Blend a mask over an image.
 * @param {cv.Mat} img
 * @param {Float32Array} mask  mw * mh values, resized to the image
 * @param {number} mw
 * @param {number} mh
 * @param {number} [alpha]  weight of the colour layer, default 0.5
 * @returns {cv.Mat} */
export function overlay(img, mask, mw, mh, alpha = 0.5) {
  const small = plane(mask, mw, mh);
  const big = new cv.Mat();
  const out = new cv.Mat();

  cv.resize(small, big, new cv.Size(img.cols, img.rows), 0, 0, cv.INTER_LINEAR);
  cv.addWeighted(img, 1 - alpha, big, alpha, 0, out);

  return out;
}

/* Convert an image into a model input.
 * @param {cv.Mat} img
 * @param {object} [o]
 * @param {number|number[]} [o.size]  [w, h] or one number for a square, default: the image size
 * @param {number[]} [o.mean]   per channel in 0..1 units after scaling, default [0, 0, 0]
 * @param {number[]} [o.std]    per channel, default [1, 1, 1]
 * @param {number} [o.scale]    applied to the 0..255 values first, default 1 / 255
 * @param {boolean} [o.rgb]     channel order RGB (default) or BGR
 * @param {string} [o.layout]   'nchw' (default) or 'nhwc'
 * @returns {{ data: Float32Array, dims: number[] }}  feed to new Tensor('float32', data, dims) */
export function toBlob(img, o = {}) {
  const { scale = 1 / 255, rgb = true, layout = 'nchw', mean = [0, 0, 0], std = [1, 1, 1] } = o;
  const size = o.size === undefined ? [img.cols, img.rows] : typeof o.size == 'number' ? [o.size, o.size] : o.size;
  const [w, h] = size;
  const blob = cv.blobFromImage(img, scale, new cv.Size(w, h), new cv.Scalar(0, 0, 0), rgb, false);
  const src = blob.data32F;
  const plane = w * h;
  const data = new Float32Array(3 * plane);

  /* blobFromImage is NCHW with scale applied; mean and std per channel are applied here */
  for(let c = 0; c < 3; c++)
    for(let i = 0; i < plane; i++) {
      const v = (src[c * plane + i] - mean[c]) / std[c];

      if(layout == 'nhwc') data[i * 3 + c] = v;
      else data[c * plane + i] = v;
    }

  return { data, dims: layout == 'nhwc' ? [1, h, w, 3] : [1, 3, h, w] };
}
