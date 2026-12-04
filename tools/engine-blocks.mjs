#!/usr/bin/env node
/*
 * engine-blocks.mjs - the building blocks of the glassloom organ on labsound (qjsm) and on Chrome, side by side.
 *
 *   node tools/engine-blocks.mjs [hz]
 *
 * Runs tools/engine-blocks.js under qjsm and the same blocks in headless Chrome (web/engine-blocks.html), prints
 * both rows per block. QJSM names the binary (default qjsm).
 */
import { execFileSync } from 'node:child_process';
import { openPage } from '../web/chrome-cdp.mjs';
import { serve } from '../web/serve.mjs';

const hz = +(process.argv[2] ?? 440);
const env = { ...process.env, QUICKJS_MODULE_PATH: process.env.QUICKJS_MODULE_PATH ?? '/usr/local/lib/x86_64-linux-gnu/quickjs' };
const lab = JSON.parse(execFileSync(process.env.QJSM ?? 'qjsm', [new URL('engine-blocks.js', import.meta.url).pathname, String(hz)], { env, encoding: 'utf8' }));
const server = await serve(0);
const page = await openPage(`http://127.0.0.1:${server.address().port}/web/engine-blocks.html`);
let chrome;

try {
  for(let i = 0; i < 300 && !(await page.evaluate('window.ready === true')); i++) await new Promise(r => setTimeout(r, 100));

  chrome = await page.evaluate(`runBlocks(${hz})`);
} finally {
  await page.close();
  server.close();
}

const f = a => a.map(x => String(x).padStart(7)).join('');

for(const l of lab) {
  const c = chrome.find(x => x.name === l.name);

  console.log(l.name);
  console.log(`  labsound peak ${String(l.peak).padStart(7)} head ${String(l.head).padStart(7)} tail ${String(l.tail).padStart(7)} bands${f(l.bands)} harm${f(l.harm)}`);
  console.log(`  chrome   peak ${String(c.peak).padStart(7)} head ${String(c.head).padStart(7)} tail ${String(c.tail).padStart(7)} bands${f(c.bands)} harm${f(c.harm)}`);
}
