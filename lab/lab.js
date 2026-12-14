/*
 * lab.js - playground for ONNX models: search, download, inspect, run, look.
 *
 *   qjsm -i lab/lab.js       the helpers below are globals in the REPL
 *   qjsm lab/lab.js script   run a script with them (scriptArgs[1] is its path)
 *
 * Type help() in the REPL. Everything is also importable from lab/*.js.
 */
import * as hf from "./ort-shell.js";
import * as image from "./image.js";
import * as audio from "./audio.js";
import * as tasks from "./tasks.js";
import * as tracing from "./trace.js";
import { open as openModel, Model, stats, topK, softmax } from "./model.js";
import process from "process";

const mb = n => (n / 1048576).toFixed(1);

/* print a search result like tools/hf-search.js */
function print(found) {
  for(const m of found) {
    console.log(`${m.id}  [${m.task || "-"}]  ${m.downloads} downloads, ${m.likes} likes`);
    console.log(`    ${m.url}`);

    if(m.description) console.log(`    ${m.description}`);

    for(const f of m.files.slice(0, 6)) console.log(`    ${mb(f.size).padStart(8)} MB  ${f.file}${f.data ? "  +data" : ""}`);

    if(m.files.length > 6) console.log(`    ... ${m.files.length - 6} more`);
  }

  return found.length + " models";
}

/* search the Hub and print: find('segmentation', { fp32: true, maxMb: 50 }) or find({ music: true }) */
async function find(q, o = {}) {
  if(typeof q == "object") [q, o] = [undefined, q];

  return print(await hf.search({ q, ...o }));
}

/* download a model and open it: fetchModel('owner/name', { file }) */
async function fetchModel(id, o = {}) {
  const r = await hf.download(id, o);

  console.log(r.files.join("\n"));

  return openModel(r.path);
}

/* inspect a model: inputs, outputs, a zero run when it can be made */
function info(m) {
  console.log(m.describe());

  if(m.labels) console.log(`${m.labels.length} labels, e.g. ${m.labels.slice(0, 5).join(", ")}`);

  return m;
}

/* run with zeros (or random) inputs and print the output summary */
function probe(m, o = {}) {
  const { outputs, ms } = m.run(m.fakeInputs(o), o.repeat ?? 3);

  console.log(`${ms.toFixed(1)} ms\n${m.summarize(outputs)}`);

  return outputs;
}

function help() {
  return `lab: ONNX model playground

  search       find('text', { task, audio, music, fp32, maxMb, limit, sort })  print Hub models
               hf.search(o) returns the data, hf.describe(id), hf.files(id)
  download     m = await fetchModel('owner/name', { file })   download and open
               hf.download(id, o)  only download
  open         m = openModel('models/x/model.onnx')     Model: m.inputs, m.outputs, m.labels
  inspect      info(m)   probe(m, { random, dims: { input: [1, 3, 224, 224] } })
  run          m.run(feed, repeat)  m.fakeInputs(o)  m.summarize(outputs)  new Tensor(type, data, dims)
  images       im = image.load(file)  image.show(im)  image.save(im, file)
               image.toBlob(im, { size, mean, std, scale, rgb, layout })
               image.plane(data, w, h)  image.overlay(im, mask, w, h)
  audio        audio.loadMono(file, rate)  audio.saveWav(file, data, rate)
  presets      tasks.classify(m, file)  tasks.segment(m, file)  tasks.classifyAudio(m, file)
               tasks.vectorize(m, file, { smooth, epsilon, minArea })  -> { svg, traced }
  tracing      t = trace(mask, w, h, { size, threshold, labels, epsilon, minArea, smooth })  t.paths  t.svg({ fill, href })
               saveSvg(file, svg)
  numbers      stats(a)  topK(a, k)  softmax(a)

images open in $LAB_VIEWER (default xdg-open), files go to $LAB_OUT (default out/lab)`;
}

Object.assign(globalThis, { hf, image, audio, tasks, trace: tracing.trace, saveSvg: tracing.saveSvg, Model, openModel, stats, topK, softmax, find, fetchModel, info, probe, help });

/* only as the main script: ort-shell.js imports this file for the globals alone */
if(import.meta.main) {
  if(process.argv[2]) await import(new URL(process.argv[2], "file://" + process.cwd() + "/").href);
  else console.log("lab ready, help() lists the helpers");
}
