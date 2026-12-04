/*
 * chrome-cdp.mjs - open a page in headless Chrome and talk to it over the DevTools protocol.
 *
 *   const page = await openPage(url);                    // starts Chrome, opens the url
 *   const v = await page.evaluate('1 + 1');               // value of an expression, promises are awaited
 *   page.logs                                             // console lines and exceptions of the page so far
 *   await page.close();                                   // kills Chrome, removes its profile directory
 *
 * Uses node's global WebSocket and fetch (node 22), no packages. CHROME names the binary (default google-chrome).
 * Used by web/inverse-synth-browser-test.mjs and tools/render-dataset-browser.mjs.
 */
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const sleep = ms => new Promise(r => setTimeout(r, ms));

export async function openPage(url, { chrome = process.env.CHROME ?? 'google-chrome', args = [] } = {}) {
  const port = 9300 + Math.floor(Math.random() * 600);
  const dir = mkdtempSync(join(tmpdir(), 'chrome-cdp-'));
  const proc = spawn(chrome, ['--headless=new', '--no-sandbox', '--disable-gpu', `--remote-debugging-port=${port}`, `--user-data-dir=${dir}`, ...args, 'about:blank'], { stdio: 'ignore' });
  const logs = [];
  let tab;

  /* Chrome can take a while to come up on a loaded machine */
  for(let i = 0; i < 200 && !tab; i++) {
    try {
      tab = await (await fetch(`http://127.0.0.1:${port}/json/new?${encodeURIComponent(url)}`, { method: 'PUT' })).json();
    } catch(e) {
      await sleep(200);
    }
  }

  const close = async () => {
    proc.kill();
    await sleep(100);
    rmSync(dir, { recursive: true, force: true });
  };

  if(!tab) {
    await close();
    throw new Error(`${chrome} did not start`);
  }

  const ws = new WebSocket(tab.webSocketDebuggerUrl);
  const pending = new Map();
  let id = 0;

  await new Promise(ok => (ws.onopen = ok));

  ws.onmessage = ev => {
    const m = JSON.parse(ev.data);

    if(m.id && pending.has(m.id)) pending.get(m.id)(m);
    else if(m.method === 'Runtime.consoleAPICalled') logs.push(m.params.args.map(a => a.value ?? a.description).join(' '));
    else if(m.method === 'Runtime.exceptionThrown') logs.push('exception: ' + (m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text));
  };

  const call = (method, params = {}) =>
    new Promise(ok => {
      const n = ++id;

      pending.set(n, ok);
      ws.send(JSON.stringify({ id: n, method, params }));
    });

  await call('Runtime.enable');

  return {
    logs,
    async evaluate(expression) {
      const r = (await call('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })).result;

      if(r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);

      return r.result.value;
    },
    async close() {
      ws.close();
      await close();
    }
  };
}
