// the inverse synth page in headless Chrome: node web/inverse-synth-browser-test.mjs [renders] [synth]
// serves the checkouts (web/serve.mjs), opens /web/inverse-synth.html?selftest through the DevTools protocol
// (web/chrome-cdp.mjs) and waits for the #out line: a long run in wasm is real time, which --dump-dom would not wait for
import { openPage } from './chrome-cdp.mjs';
import { serve } from './serve.mjs';

const refine = process.argv[2] ?? '24';
const synth = process.argv[3] ?? '';
const server = await serve(0);
const url = `http://127.0.0.1:${server.address().port}/web/inverse-synth.html?selftest&refine=${refine}${synth ? `&synth=${synth}` : ''}`;
let result = '', status = '', page;

try {
  page = await openPage(url);

  const t0 = Date.now();

  while(Date.now() - t0 < 600000) {
    result = await page.evaluate("document.getElementById('out')?.textContent ?? ''");
    status = await page.evaluate("document.getElementById('status')?.textContent ?? ''");

    if(result) break;

    await new Promise(r => setTimeout(r, 1000));
  }
} finally {
  await page?.close();
  server.close();
}

console.log(`status: ${status}`);
console.log(result || 'no #out in the page');

if(page?.logs.length) console.log('console:\n  ' + page.logs.slice(-8).join('\n  '));

if(!result.startsWith('selftest ok')) process.exit(1);
