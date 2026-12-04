// the inverse synth page in headless Chrome: node web/inverse-synth-browser-test.mjs [synth]
// serves the checkouts (web/serve.mjs), loads /web/inverse-synth.html?selftest and prints the #out line
import { execFileSync } from 'node:child_process';
import { serve } from './serve.mjs';

const refine = process.argv[2] ?? '24';
const server = await serve(0);
const url = `http://127.0.0.1:${server.address().port}/web/inverse-synth.html?selftest&refine=${refine}`;
let dom = '';

try {
  dom = execFileSync('google-chrome', ['--headless=new', '--no-sandbox', '--disable-gpu', '--virtual-time-budget=120000', '--dump-dom', url], { encoding: 'utf8', timeout: 240000, maxBuffer: 1 << 26 });
} finally {
  server.close();
}

const out = /<pre id="out">([^<]*)<\/pre>/.exec(dom)?.[1] ?? '';
const status = /<p id="status"[^>]*>([^<]*)<\/p>/.exec(dom)?.[1] ?? '';

console.log(`status: ${status}`);
console.log(out || 'no #out in the page');

if(!out.startsWith('selftest ok')) process.exit(1);
