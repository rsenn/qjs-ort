// imgproc-serve-test.js - `ort-imgproc serve`: ready line, ids, in-order answers, a failing request that does not end the server.
//
//   QUICKJS_MODULE_PATH=build/x86_64-linux-debug qjsm tests/imgproc-serve-test.js [path/to/ort-imgproc.js]
//
// Needs the RMBG-1.4 weights where ort-imgproc finds them (see the header of tools/ort-imgproc.js) and the installed
// opencv-imgproc; CPU is forced so that the test does not depend on a GPU.

import * as cv from 'opencv';
import * as std from 'std';
import * as os from 'os';

const tool = scriptArgs[1] || new URL('../tools/ort-imgproc.js', import.meta.url).pathname;
const dir = `${std.getenv('TMPDIR') || '/tmp'}/imgproc-serve-test-${os.getpid ? os.getpid() : 0}-${Date.now()}`;
let failed = 0;
const check = (name, ok) => {
  console.log(ok ? 'ok  ' : 'FAIL', name);
  if(!ok) failed++;
};

os.mkdir(dir, 0o700);

// a 320x240 disc on a plain background, enough for a matte
const input = `${dir}/in.png`;
const frame = new cv.Mat(240, 320, cv.CV_8UC3, [200, 200, 200]);

cv.circle(frame, new cv.Point(160, 120), 70, [30, 60, 200], -1);
cv.imwrite(input, frame);

const req = [
  { id: 'a', args: ['cutout', '--in', input, '--out', `${dir}/a.png`, '--quality', 'normal'] },
  { id: 'b', args: ['cutout', '--in', `${dir}/missing.png`, '--out', `${dir}/b.png`, '--quality', 'normal'] },
  { id: 'c', args: ['cutout', '--in', input, '--out', `${dir}/c.png`, '--quality', 'normal'] },
];

const f = std.open(`${dir}/req.ndjson`, 'w');
for(const r of req) f.puts(JSON.stringify(r) + '\n');
f.close();

const p = std.popen(`WB_ORT_PROVIDER=cpu qjsm '${tool}' serve < '${dir}/req.ndjson' 2>/dev/null`, 'r');
const lines = [];
let l;
while((l = p.getline()) !== null) if(l.startsWith('{')) lines.push(JSON.parse(l));
const status = p.close();

const ready = lines.find(m => m.event == 'ready');
const result = id => lines.find(m => m.id == id && m.event == 'result');
const order = lines.filter(m => m.event == 'result').map(m => m.id).join('');

check('exit status 0 when stdin closes', status == 0);
check('ready line has pid and providers', ready && ready.pid > 0 && Array.isArray(ready.providers));
check('request a ok with rmbg-1.4', result('a')?.ok === true && result('a').model?.name == 'rmbg-1.4');
check('request b fails with a result, server goes on', result('b')?.ok === false && !!result('b').error?.code);
check('request c ok after the failure', result('c')?.ok === true);
check('answers in request order', order == 'abc');
check('every line of a request carries its id', lines.filter(m => m.event != 'ready').every(m => typeof m.id == 'string'));
check('output files written', os.stat(`${dir}/a.png`)[1] == 0 && os.stat(`${dir}/c.png`)[1] == 0);

std.popen(`rm -rf '${dir}'`, 'r').close();
console.log(failed ? `${failed} FAILED` : 'all ok');
std.exit(failed ? 1 : 0);
