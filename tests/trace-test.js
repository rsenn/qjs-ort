// trace-test.js - lab/trace.js on synthetic masks (no model, no network)

import { trace } from '../lab/trace.js';

let failed = 0;
const check = (name, ok) => {
  console.log(ok ? 'ok  ' : 'FAIL', name);
  if(!ok) failed++;
};

// a ring: disc of radius 14 with a hole of radius 6, in a 40x40 soft mask
const w = 40, h = 40;
const ring = new Float32Array(w * h);

for(let y = 0; y < h; y++)
  for(let x = 0; x < w; x++) {
    const r = Math.hypot(x - 19.5, y - 19.5);
    ring[y * w + x] = r <= 14 && r >= 6 ? 0.9 : 0.1;
  }

const want = Math.PI * (14 * 14 - 6 * 6);
const t = trace(ring, w, h);

check('one path', t.paths.length == 1);
check('outer outline plus one hole', t.paths[0].polygons.length == 2);
check(`area within 10% of ${want.toFixed(0)}: ${t.paths[0].area.toFixed(0)}`, Math.abs(t.paths[0].area - want) < want * 0.1);
check('svg has the path and evenodd', /<path d="M/.test(t.svg()) && /evenodd/.test(t.svg()));

const big = trace(ring, w, h, { size: [80, 80] });
check('size scales the area by 4', Math.abs(big.paths[0].area / t.paths[0].area - 4) < 0.4);
check('svg size follows', /width="80" height="80"/.test(big.svg()));

check('smooth writes cubic segments', /C/.test(trace(ring, w, h, { smooth: true }).paths[0].d));
check('minArea drops it', trace(ring, w, h, { minArea: 1e6 }).paths.length == 0);

// label map: two squares with labels 1 and 2, background 0
const lab = new Uint8Array(w * h);

for(let y = 4; y < 14; y++) for(let x = 4; x < 14; x++) lab[y * w + x] = 1;
for(let y = 20; y < 36; y++) for(let x = 20; x < 36; x++) lab[y * w + x] = 2;

const l = trace(lab, w, h, { labels: true, size: [160, 160] });
check('two labels, two paths', l.paths.length == 2 && l.paths.map(p => p.label).sort().join() == '1,2');
check('label areas scale (16x16 square at 4x: ~64x64 = 4096)', Math.abs(l.paths[0].area - 4096) < 500);
check('label colours differ', new Set(l.svg().match(/fill="hsl[^"]*"/g)).size == 2);

console.log(failed ? `${failed} failed` : 'all passed');
process.exit(failed ? 1 : 0);
