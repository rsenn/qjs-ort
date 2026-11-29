// playground-limits.mjs - upload sizes against the ort-playground server (run with node, which has WebSocket).
//
//   node tests/playground-limits.mjs ws://127.0.0.1:18780/
//
// A file up to maxUploadMB (8) reaches the decoder (bytes that are no picture give "could not be read"),
// a larger one is refused before decoding.

const ws = new WebSocket(process.argv[2] || 'ws://127.0.0.1:18780/');
ws.binaryType = 'arraybuffer';

const cases = [[1, 'that file could not be read'], [7.5, 'that file could not be read'], [9, 'files up to 8 MB, please']];
let failed = 0;
let i = 0;

function next() {
  if(i >= cases.length) {
    console.log(failed ? `${failed} failed` : 'all passed');
    process.exit(failed ? 1 : 0);
  }

  const [mb, want] = cases[i++];
  const n = Math.round(mb * 1048576);
  const head = new TextEncoder().encode(JSON.stringify({ id: i, task: 'classify' }));
  const out = new Uint8Array(4 + head.length + n);

  new DataView(out.buffer).setUint32(0, head.length, true);
  out.set(head, 4);
  out.fill(7, 4 + head.length);
  ws.send(out.buffer);
  ws._want = [mb, want];
  ws._timer = setTimeout(() => { console.log('FAIL', mb, 'MB: no answer in 10 s'); process.exit(1); }, 10000);
}

ws.addEventListener('open', next);
ws.addEventListener('message', e => {
  if(typeof e.data != 'string') return;

  const m = JSON.parse(e.data);

  if(!m.error && !m.result) return;

  clearTimeout(ws._timer);

  const ok = m.error === ws._want[1];

  console.log(ok ? 'ok  ' : 'FAIL', `${ws._want[0]} MB upload: ${m.error || 'result'}`);
  if(!ok) failed++;
  next();
});
