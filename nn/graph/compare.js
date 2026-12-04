/*
 * compare.js - render a list of patch graphs and measure them, the same
 * code on qjsm (labsound) and in a page (the browser's engine), so the two
 * can be compared (tools/graph-compare.mjs).
 *
 *   const items = randomItems(count, seed);       // [{ graph, midi }]
 *   const rows = await measure(items);            // [{ types, peak, feat }]
 *
 * Graph i of randomItems is randomGraph(rng(seed * 1000003 + i)) at the
 * note 36 + (i * 7) % 55. feat is the log-mel of the peak-normalised audio.
 */
import { randomGraph, defaultProtocol } from './graph.js';
import { renderGraph, normalizePeak } from './webaudio.js';
import { rng } from '../synths/params.js';
import { logMel, melFilterbank, defaultConfig } from '../features.js';

export const randomItems = (count, seed) => Array.from({ length: count }, (_, i) => ({ graph: randomGraph(rng(seed * 1000003 + i)), midi: 36 + ((i * 7) % 55) }));

export async function measure(items) {
  const cfg = defaultConfig, fb = melFilterbank(cfg), rows = [];

  for(const { graph, midi } of items) {
    const raw = await renderGraph(graph, midi, defaultProtocol, cfg.sampleRate, { normalize: false });

    rows.push({ types: graph.nodes.map(n => n.type).join(' '), peak: raw.reduce((m, x) => Math.max(m, Math.abs(x)), 0), feat: Array.from(logMel(normalizePeak(raw), cfg, fb).data, x => +x.toFixed(2)) });
  }

  return rows;
}
