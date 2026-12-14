/*
 * trace.js - turn a mask into outlines and SVG paths (OpenCV, quickjs only).
 *
 * The mask is what a segmentation or edge model gives: a float plane (a
 * probability map, thresholded) or a label map (one outline set per label).
 * Outlines come from findContours, are simplified with approxPolyDP and
 * written as SVG paths, a hole becoming a sub path of its parent (use
 * fill-rule evenodd, the paths carry it).
 */
import * as cv from "opencv";
import fs from "fs";
import path from "path";
import { range } from "./image.js";

/* polygon area, positive whatever the winding */
function area(pts) {
  let s = 0;

  for(let i = 0; i < pts.length; i++) {
    const [x0, y0] = pts[i];
    const [x1, y1] = pts[(i + 1) % pts.length];

    s += x0 * y1 - x1 * y0;
  }

  return Math.abs(s) / 2;
}

/* Move every vertex of a polygon by d along its bisector, outwards when d is positive and the polygon is
 * an outer outline. findContours runs through the centres of the border pixels, half a pixel inside the
 * true edge of the mask; growing the foreground by that half pixel (outer outlines out, holes in) puts the
 * outline where the pixels end. */
function grow(pts, d, hole) {
  const n = pts.length;
  const sign = (hole ? -1 : 1) * (signedArea(pts) > 0 ? 1 : -1);
  const out = [];

  for(let i = 0; i < n; i++) {
    const a = pts[(i + n - 1) % n];
    const b = pts[i];
    const c = pts[(i + 1) % n];
    const e1 = [b[0] - a[0], b[1] - a[1]];
    const e2 = [c[0] - b[0], c[1] - b[1]];
    const l1 = Math.hypot(...e1) || 1;
    const l2 = Math.hypot(...e2) || 1;
    const n1 = [(sign * e1[1]) / l1, (-sign * e1[0]) / l1];
    const n2 = [(sign * e2[1]) / l2, (-sign * e2[0]) / l2];
    const m = [n1[0] + n2[0], n1[1] + n2[1]];
    const lm = Math.hypot(...m) || 1;
    const k = d / Math.max(0.5, (m[0] * n1[0] + m[1] * n1[1]) / lm);

    out.push([b[0] + (m[0] / lm) * k, b[1] + (m[1] / lm) * k]);
  }

  return out;
}

function signedArea(pts) {
  let s = 0;

  for(let i = 0; i < pts.length; i++) {
    const [x0, y0] = pts[i];
    const [x1, y1] = pts[(i + 1) % pts.length];

    s += x0 * y1 - x1 * y0;
  }

  return s;
}

const num = v => String(Math.round(v * 10) / 10);

/* closed polygon as an SVG sub path: straight segments, or a Catmull-Rom spline as cubic Béziers */
function subPath(pts, smooth) {
  const n = pts.length;

  if(!smooth || n < 4) return "M" + pts.map(([x, y]) => `${num(x)} ${num(y)}`).join("L") + "Z";

  const k = typeof smooth == "number" ? smooth : 1;
  let d = `M${num(pts[0][0])} ${num(pts[0][1])}`;

  for(let i = 0; i < n; i++) {
    const p0 = pts[(i + n - 1) % n];
    const p1 = pts[i];
    const p2 = pts[(i + 1) % n];
    const p3 = pts[(i + 2) % n];

    d += `C${num(p1[0] + ((p2[0] - p0[0]) / 6) * k)} ${num(p1[1] + ((p2[1] - p0[1]) / 6) * k)} ${num(p2[0] - ((p3[0] - p1[0]) / 6) * k)} ${num(p2[1] - ((p3[1] - p1[1]) / 6) * k)} ${num(p2[0])} ${num(p2[1])}`;
  }

  return d + "Z";
}

/* outlines of one binary image: outer contours with their holes */
function outlines(bin, epsilon, minArea, sx, sy) {
  const contours = new cv.MatVector();
  const hier = new cv.Mat();
  const out = [];

  cv.findContours(bin, contours, hier, cv.RETR_CCOMP, cv.CHAIN_APPROX_NONE);

  const h = hier.data32S;
  const poly = (i, hole) => {
    const ap = new cv.Mat();
    const pts = [];

    cv.approxPolyDP(contours.get(i), ap, epsilon, true);

    const d = ap.data32S;

    for(let j = 0; j + 1 < d.length; j += 2) pts.push([(d[j] + 0.5) * sx, (d[j + 1] + 0.5) * sy]);

    return pts.length >= 3 ? grow(pts, 0.5 * Math.sqrt(sx * sy), hole) : pts;
  };

  for(let i = 0; i < contours.size(); i++) {
    if(h[i * 4 + 3] != -1) continue;

    const outer = poly(i, false);

    if(outer.length < 3 || area(outer) < minArea) continue;

    const holes = [];

    for(let c = h[i * 4 + 2]; c != -1; c = h[c * 4]) {
      const hole = poly(c, true);

      if(hole.length >= 3 && area(hole) >= minArea) holes.push(hole);
    }

    out.push({ outer, holes });
  }

  return out;
}

/* @typedef {{ d: string, area: number, label: number, polygons: number[][][] }} TracedPath */

/**
 * Trace a mask.
 * @param {Float32Array|Uint8Array|number[]} mask  w * h values
 * @param {number} w
 * @param {number} h
 * @param {object} [o]
 * @param {number} [o.threshold]  probability maps: cut level, default the middle of the value range
 * @param {boolean} [o.labels]    the mask holds class labels: trace each value apart from `background`
 * @param {number} [o.background] label that is left out, default 0
 * @param {number[]} [o.size]     [W, H] of the target image: a probability map is resized (linear) to it first,
 *                                a label map keeps its pixels, coordinates are scaled; default the mask size
 * @param {number} [o.epsilon]    approxPolyDP tolerance in target pixels, default 1.5
 * @param {number} [o.minArea]    drop outlines smaller than this (target pixels squared), default 16
 * @param {boolean|number} [o.smooth]  Bézier curves instead of segments, a number scales the tension
 * @returns {{ width: number, height: number, paths: TracedPath[], svg: (o?: object) => string }}
 *   svg({ fill, opacity, href, stroke }) builds the document; one colour per label when none is given */
export function trace(mask, w, h, o = {}) {
  const [W, H] = o.size || [w, h];
  const { epsilon = 1.5, minArea = 16, smooth = false, background = 0 } = o;
  const paths = [];
  const jobs = [];

  if(o.labels) {
    const seen = new Set();

    for(const v of mask) if(v != background) seen.add(Math.round(v));

    for(const label of [...seen].sort((a, b) => a - b)) jobs.push({ label, test: v => Math.round(v) == label });
  } else {
    const { min, max } = range(mask);
    const t = o.threshold ?? (min + max) / 2;

    jobs.push({ label: 1, test: v => v >= t });
  }

  /* a probability map is resized as floats so the edge lands between pixels; labels cannot be blended */
  let plane = mask;
  let pw = w;
  let ph = h;

  if(!o.labels && (W != w || H != h)) {
    const src = new cv.Mat(h, w, cv.CV_32FC1);
    const dst = new cv.Mat();

    src.data32F.set(mask);
    cv.resize(src, dst, new cv.Size(W, H), 0, 0, cv.INTER_LINEAR);
    plane = dst.data32F.slice();
    pw = W;
    ph = H;
  }

  const sx = o.labels ? W / w : 1;
  const sy = o.labels ? H / h : 1;

  for(const { label, test } of jobs) {
    const bin = new cv.Mat(ph, pw, cv.CV_8UC1);
    const bytes = new Uint8Array(pw * ph);

    for(let i = 0; i < bytes.length; i++) bytes[i] = test(plane[i]) ? 255 : 0;

    bin.data.set(bytes);

    for(const { outer, holes } of outlines(bin, epsilon / (o.labels ? sx : 1), minArea / (sx * sy), sx, sy)) {
      const polygons = [outer, ...holes];

      paths.push({ d: polygons.map(p => subPath(p, smooth)).join(""), area: area(outer) - holes.reduce((a, p) => a + area(p), 0), label, polygons });
    }
  }

  paths.sort((a, b) => b.area - a.area);

  return {
    width: W,
    height: H,
    paths,
    svg({ fill, opacity = 1, href, stroke } = {}) {
      const hue = l => `hsl(${Math.round(l * 137.5) % 360} 70% 50%)`;
      const body = paths.map(p => `<path d="${p.d}" fill="${fill ?? (o.labels ? hue(p.label) : "#000")}" fill-rule="evenodd"${stroke ? ` stroke="${stroke}"` : ""}/>`);

      return `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">\n${href ? `<image href="${href}" width="${W}" height="${H}"/>\n` : ""}<g opacity="${opacity}">\n${body.join("\n")}\n</g>\n</svg>\n`;
    },
  };
}

/* @param {string} file
 * @param {string} svg
 * @returns {string} file */
export function saveSvg(file, svg) {
  fs.mkdirSync(path.dirname(file) || ".", { recursive: true });
  fs.writeFileSync(file, svg);

  return file;
}
