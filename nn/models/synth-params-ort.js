/*
 * synth-params-ort.js - the inverse synth model on ONNX Runtime: log-mel features of a note (plus its MIDI pitch)
 * -> synth parameter labels, the same answer as nn/models/synth-params.js from the .onnx that
 * train/onnx_export.py writes. predict() returns a Promise.
 *
 *   const model = await SynthParamsOrt.load(onnxBytesOrUrl, meta);   // meta: the .meta.json next to the .onnx
 *   const labels = await model.predict(melData, midi);               // see nn/synths/params.js
 *
 * 'ort' is the native module on qjsm (ort.so) and web/ort-web.mjs in a page (an import map), so this runs in
 * both. model.spec, model.features and predict() are what nn/synths/match.js matchNoteAsync() needs.
 */
import { Session, Tensor } from 'ort';
import { decodeHead } from './synth-params.js';

export class SynthParamsOrt {
  #session;

  constructor(session, meta) {
    this.#session = session;
    this.meta = meta;
    this.spec = meta.spec;
    this.features = meta.features;
  }

  /* model: the .onnx as an ArrayBuffer or typed array (or a URL string in a page); meta: the parsed .meta.json */
  static async load(model, meta, options) {
    return new SynthParamsOrt(await Session.create(model, options), meta);
  }

  /* raw head output for a [frames * nMels] log-mel and a MIDI note */
  async forward(mel, midi) {
    const { frames, features } = this.meta;
    const out = await this.#session.run({
      mel: new Tensor('float32', Float32Array.from(mel), [1, frames, features.nMels]),
      midi: new Tensor('float32', Float32Array.of(midi), [1])
    });

    return out.out.data;
  }

  async predict(mel, midi) {
    return decodeHead(this.meta, await this.forward(mel, midi));
  }

  release() {
    this.#session.release();
  }
}
