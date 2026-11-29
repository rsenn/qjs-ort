// lab-test.js - offline checks of lab/image.js and lab/model.js (no network, no model file)

import * as cv from 'opencv';
import { toBlob, plane, overlay, range } from '../lab/image.js';
import { stats, topK, softmax } from '../lab/model.js';

let failed = 0;
const check = (name, ok) => {
  console.log(ok ? 'ok  ' : 'FAIL', name);
  if(!ok) failed++;
};

// a 2x2 image: B, G, R, white (BGR order)
const img = new cv.Mat(2, 2, cv.CV_8UC3);
img.data.set([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);

const a = toBlob(img, { size: 2 });
check('nchw dims', a.dims.join() == '1,3,2,2');
check('rgb: red plane first pixel is 0, third is 1', a.data[0] == 0 && a.data[2] == 1);

const b = toBlob(img, { size: 2, layout: 'nhwc', rgb: false });
check('nhwc dims', b.dims.join() == '1,2,2,3');
check('bgr nhwc: first pixel is blue', b.data[0] == 1 && b.data[1] == 0 && b.data[2] == 0);

const c = toBlob(img, { size: 2, mean: [0.5, 0.5, 0.5], std: [0.5, 0.5, 0.5] });
check('mean and std: white maps to 1', Math.abs(c.data[3] - 1) < 1e-6);

const p = plane(new Float32Array([0, 1, 2, 3]), 2, 2, null);
check('plane scales min..max to 0..255', p.data[0] == 0 && p.data[3] == 255);
check('overlay keeps the image size', overlay(img, new Float32Array([0, 1, 2, 3]), 2, 2).cols == 2);

check('range', range([3, -1, 7]).min == -1 && range([3, -1, 7]).max == 7);
check('stats', stats(new Float32Array([1, 2, 3])).mean == 2);
check('topK', topK([0.1, 0.7, 0.2], 2).map(x => x.index).join() == '1,2');
check('softmax sums to 1', Math.abs(softmax([1, 2, 3]).reduce((x, y) => x + y) - 1) < 1e-6);

console.log(failed ? `${failed} failed` : 'all passed');
process.exit(failed ? 1 : 0);
