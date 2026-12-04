// the inverse synth page in headless Chrome: node web/inverse-synth-browser-test.mjs [renders] [synth]
// serves the checkouts (web/serve.mjs), opens /web/inverse-synth.html?selftest through the DevTools protocol
// and waits for the #out line, because a long run in wasm is real time, which --dump-dom would not wait for
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { serve } from './serve.mjs';

const refine = process.argv[2] ?? '24';
const synth = process.argv[3] ?? '';
const server = await serve(0);
const port = 9300 + Math.floor(Math.random() * 600);
const dir = mkdtempSync(join(tmpdir(), 'inv-synth-'));
const url = `http://127.0.0.1:${server.address().port}/web/inverse-synth.html?selftest&refine=${refine}${synth ? `&synth=${synth}` : ''}`;
const chrome = spawn('google-chrome', ['--headless=new', '--no-sandbox', '--disable-gpu', `--remote-debugging-port=${port}`, `--user-data-dir=${dir}`, 'about:blank'], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
let result = '', status = '', logs = [];

try {
  let list;

  for(let i = 0; i < 200 && !list; i++) {
    try {
      list = await (await fetch(`http://127.0.0.1:${port}/json/new?${encodeURIComponent(url)}`, { method: 'PUT' })).json();
    } catch(e) {
      await sleep(200);
    }
  }

  const ws = new WebSocket(list.webSocketDebuggerUrl);
  let id = 0;
  const pending = new Map();

  await new Promise(ok => (ws.onopen = ok));
  ws.onmessage = ev => {
    const m = JSON.parse(ev.data);

    if(m.id && pending.has(m.id)) pending.get(m.id)(m);
    else if(m.method === 'Runtime.consoleAPICalled') logs.push(m.params.args.map(a => a.value ?? a.description).join(' '));
    else if(m.method === 'Runtime.exceptionThrown') logs.push('exception: ' + (m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text));
  };

  const call = (method, params = {}) => new Promise(ok => { const n = ++id; pending.set(n, ok); ws.send(JSON.stringify({ id: n, method, params })); });
  const get = async expr => (await call('Runtime.evaluate', { expression: expr, returnByValue: true })).result?.result?.value ?? '';

  await call('Runtime.enable');

  const t0 = Date.now();

  while(Date.now() - t0 < 600000) {
    result = await get("document.getElementById('out')?.textContent ?? ''");
    status = await get("document.getElementById('status')?.textContent ?? ''");

    if(result) break;

    await sleep(1000);
  }

  ws.close();
} finally {
  chrome.kill();
  server.close();
  rmSync(dir, { recursive: true, force: true });
}

console.log(`status: ${status}`);
console.log(result || 'no #out in the page');

if(logs.length) console.log('console:\n  ' + logs.slice(-8).join('\n  '));

if(!result.startsWith('selftest ok')) process.exit(1);
