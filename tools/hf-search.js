/*
 * hf-search.js - find ONNX models on Hugging Face that qjs-ort can run.
 *
 *   qjsm tools/hf-search.js [search words] [options]
 *
 * Run it with --help for the options. The work is done by lab/ort-shell.js, the
 * same functions the lab REPL uses.
 */
import path from 'path';
import process from 'process';
import { search, download } from '../lab/ort-shell.js';

const usage = `usage: hf-search.js [search words] [options]

  --task T       pipeline tag, e.g. audio-classification, text-to-audio
  --audio        search the audio tasks (classification, audio-to-audio,
                 text-to-audio, voice activity, speech recognition, tts)
  --music        models tagged "music" plus the music-related audio tasks
  --author A     only models of this user or organisation
  --sort S       downloads (default), likes, lastModified
  --limit N      models to list, default 10
  --max-mb N     leave out onnx files larger than N MB
  --fp32         leave out float16 and quantised files
  --no-desc      do not fetch the model card for a description
  --json         print the result as JSON
  --download ID  fetch one repository file, ID is owner/name
  --file PATH    the file to fetch, default: the smallest fp32 .onnx
  --out DIR      where to write it, default: models
  --token T      access token, default: the HF_TOKEN environment variable
  -h, --help     this text
`;

const flags = ['fp32', 'json', 'audio', 'music', 'noDesc'];
const values = ['task', 'author', 'sort', 'limit', 'maxMb', 'download', 'file', 'out', 'token'];
const opt = {};
const words = [];
const args = process.argv.slice(2);

function fail(msg) {
  process.stderr.write(`hf-search: ${msg}\n`);
  process.exit(1);
}

for(let i = 0; i < args.length; i++) {
  const a = args[i];

  if(a == '-h' || a == '--help') {
    process.stdout.write(usage);
    process.exit(0);
  }

  if(a.startsWith('--')) {
    const k = a.slice(2).replace(/-(\w)/g, (m, c) => c.toUpperCase());

    if(flags.includes(k)) {
      opt[k] = true;
      continue;
    }
    if(!values.includes(k)) fail(`unknown option ${a}`);
    if(i + 1 >= args.length) fail(`${a} needs a value`);
    opt[k] = args[++i];
  } else words.push(a);
}

if(opt.token) process.env.HF_TOKEN = opt.token;

const mb = n => (n / 1048576).toFixed(1);

try {
  if(opt.download) {
    const r = await download(opt.download, { file: opt.file, out: opt.out });

    for(const f of r.files) console.log(f);
    console.log(`\nqjsm -i lab/lab.js   then   m = open('${r.path}')`);
  } else {
    const found = await search({ q: words.join(' ') || undefined, task: opt.task, author: opt.author, sort: opt.sort, limit: +opt.limit || 10, maxMb: +opt.maxMb || 0, fp32: opt.fp32, audio: opt.audio, music: opt.music, desc: !opt.noDesc });

    if(opt.json) console.log(JSON.stringify(found, null, 2));
    else
      for(const m of found) {
        console.log(`${m.id}  [${m.task || '-'}]  ${m.downloads} downloads, ${m.likes} likes`);
        console.log(`    ${m.url}`);

        if(m.description) console.log(`    ${m.description}`);

        for(const f of m.files.slice(0, 6)) console.log(`    ${mb(f.size).padStart(8)} MB  ${f.file}${f.data ? '  +data' : ''}`);

        if(m.files.length > 6) console.log(`    ... ${m.files.length - 6} more`);
      }
  }
} catch(e) {
  fail(e.message);
}

process.exit(0);
