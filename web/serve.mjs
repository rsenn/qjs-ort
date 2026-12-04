#!/usr/bin/env node
/*
 * serve.mjs - a static server for the pages of web/ that need more than this checkout.
 *
 *   node web/serve.mjs [--port 8080]
 *
 *   /            this checkout (nn/, web/, out/ ...)
 *   /qjs-sound/  the qjs-sound checkout (QJS_SOUND, default ~/Sources/quickjs/qjs-sound): its wasm build and lab/
 *   /glassloom/  the glassloom checkout (GLASSLOOM, default ~/Sources/glassloom): app/synth/keys.js, the organ voice
 *
 * Listens on 127.0.0.1 only. Meant for development and the tests, not for the internet.
 */
import { createServer } from 'node:http';
import { readFile, stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(fileURLToPath(new URL('..', import.meta.url)));
const mounts = [
  ['/qjs-sound/', resolve(process.env.QJS_SOUND ?? join(homedir(), 'Sources/quickjs/qjs-sound'))],
  ['/glassloom/', resolve(process.env.GLASSLOOM ?? join(homedir(), 'Sources/glassloom'))],
  ['/', root]
];
const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm', '.onnx': 'application/octet-stream', '.css': 'text/css', '.wav': 'audio/wav', '.svg': 'image/svg+xml' };

export function serve(port = 0) {
  const server = createServer(async (req, res) => {
    try {
      const url = decodeURIComponent(new URL(req.url, 'http://x').pathname);
      const [prefix, dir] = mounts.find(([p]) => url.startsWith(p));
      let file = normalize(join(dir, url.slice(prefix.length)));

      if(file !== dir && !file.startsWith(dir + '/')) throw Object.assign(new Error('outside'), { code: 'EACCES' });
      if((await stat(file)).isDirectory()) file = join(file, 'index.html');

      const body = await readFile(file);

      res.writeHead(200, { 'content-type': types[extname(file)] ?? 'application/octet-stream', 'cache-control': 'no-store' });
      res.end(body);
    } catch(e) {
      res.writeHead(e.code === 'EACCES' ? 403 : 404, { 'content-type': 'text/plain' });
      res.end(String(e.code ?? e.message));
    }
  });

  return new Promise(ok => server.listen(port, '127.0.0.1', () => ok(server)));
}

if(process.argv[1] === fileURLToPath(import.meta.url)) {
  const i = process.argv.indexOf('--port');
  const server = await serve(i > 0 ? +process.argv[i + 1] : 8080);

  console.log(`http://127.0.0.1:${server.address().port}/web/inverse-synth.html`);
}
