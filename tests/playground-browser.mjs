// playground-browser.mjs - the playground page in headless Chrome, against a running server.
//
//   node tests/playground-browser.mjs [http://127.0.0.1:18780/] [screenshot-dir]
//
// Needs google-chrome and node (WebSocket global). Clicks "Use an example" for each task and
// checks what the page shows; with a directory it writes a PNG of every step.

import { spawn } from 'node:child_process';
import fs from 'node:fs';

const url = process.argv[2] || 'http://127.0.0.1:18780/';
const shots = process.argv[3];
const port = 9300 + Math.floor(Math.random() * 500);
const chrome = spawn(process.env.CHROME || 'google-chrome', ['--headless=new', '--no-sandbox', '--disable-gpu', `--remote-debugging-port=${port}`, '--window-size=900,1100', '--user-data-dir=/tmp/ort-playground-chrome-' + port, 'about:blank'], { stdio: 'ignore' });
let failed = 0;
const check = (name, ok) => {
  console.log(ok ? 'ok  ' : 'FAIL', name);
  if(!ok) failed++;
};
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function target() {
  for(let i = 0; i < 50; i++) {
    try {
      const list = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
      const p = list.find(t => t.type == 'page');

      if(p) return p.webSocketDebuggerUrl;
    } catch(e) {}

    await sleep(200);
  }

  throw new Error('no chrome');
}

const ws = new WebSocket(await target());
await new Promise(r => ws.addEventListener('open', r));

let n = 0;
const waiting = new Map();

ws.addEventListener('message', e => {
  const m = JSON.parse(e.data);

  if(m.id && waiting.has(m.id)) waiting.get(m.id)(m);
});

const cdp = (method, params = {}) => new Promise(r => { const id = ++n; waiting.set(id, r); ws.send(JSON.stringify({ id, method, params })); });
const js = async expr => (await cdp('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true })).result.result.value;
const until = async (expr, ms = 20000) => { for(let t = 0; t < ms; t += 200) { if(await js(expr)) return true; await sleep(200); } return false; };
const shot = async name => {
  if(!shots) return;

  fs.mkdirSync(shots, { recursive: true });
  fs.writeFileSync(`${shots}/${name}.png`, Buffer.from((await cdp('Page.captureScreenshot', { format: 'png' })).result.data, 'base64'));
};

try {
  await cdp('Page.enable');
  await cdp('Page.navigate', { url });
  check('connects to the server', await until(`document.getElementById('chip').className.includes('on')`));
  check('three tasks are offered', (await js(`document.querySelectorAll('.task').length`)) == 3);
  check('the chip names the ORT version', /ONNX Runtime \d/.test(await js(`document.getElementById('chip').textContent`)));
  check('models are listed, two ticked for a sweep', (await js(`document.querySelectorAll('.model input:checked').length`)) == 2);
  await shot('1-ready');

  /* the same example through every ticked model: one card each */
  for(const [i, name, cards] of [[0, 'classify', 2], [1, 'segment', 1], [2, 'tag', 2]]) {
    await js(`document.getElementById('status').textContent = 'starting'; document.querySelectorAll('.task input')[${i}].click()`);
    await sleep(300);
    await js(`document.getElementById('example').click()`);
    check(`${name}: finishes`, await until(`/^Done in/.test(document.getElementById('status').textContent)`));
    check(`${name}: one result card per ticked model (${cards})`, (await js(`document.querySelectorAll('#results .card').length`)) == cards);
    check(`${name}: every card shows something`, await js(`[...document.querySelectorAll('#results .card')].every(c => c.querySelector('.bar, .stage'))`));
    await shot(`${2 + i}-${name}`);

    if(name == 'segment') {
      check('segment: overlay image on top of the picture', await js(`document.querySelectorAll('.stage img').length == 2`));
      check('segment: SVG and PNG can be downloaded', await js(`!!document.querySelector('.dlsvg') && !!document.querySelector('.dlpng')`));
      await js(`[...document.querySelectorAll('.tabs button')][1].click()`);
      await shot('3b-segment-svg');
    }
  }

  await js(`document.querySelector('.copy').click()`);
  check('copy shows the qjsm script', await js(`document.querySelector('#results pre').textContent.includes('openModel')`));

  /* finding and adding a model */
  await js(`document.querySelectorAll('.task input')[0].click()`);
  await sleep(300);
  await js(`document.getElementById('findbtn').click()`);
  check('search: hits appear', await until(`document.querySelectorAll('#hits .hit').length > 0`, 30000));
  await shot('6-search');
  await js(`document.querySelector('#hits .hit button:not(:disabled)').click()`);
  check('search: a hit can be added or is refused in words', await until(`/^Added/.test(document.querySelector('#hits .hit button').textContent) || !!document.querySelector('#hits .hit .err')`, 90000));
  await shot('7-added');
  check('search: an added model shows in the list', await js(`document.querySelectorAll('.model .tag').length >= 1 || !!document.querySelector('#hits .hit .err')`));

  await js(`document.getElementById('theme').click()`);
  await shot('8-theme-toggled');

  await js(`window.__playground.state.ws.close()`);
  check('a lost connection shows as offline', await until(`document.getElementById('chip').className.includes('off')`, 4000));
} catch(e) {
  console.log('FAIL', e.message);
  failed++;
}

chrome.kill();
console.log(failed ? `${failed} failed` : 'all passed');
process.exit(failed ? 1 : 0);
