/*
 * graph-compare.js - render patch graphs on labsound and print their
 * log-mel features as JSON, one line. The graphs are random ones or a file.
 *
 *   QUICKJS_MODULE_PATH=/usr/local/lib/x86_64-linux-gnu/quickjs \
 *     qjsm tools/graph-compare.js <count> <seed>
 *   qjsm tools/graph-compare.js --file items.json    // [{ graph, midi }]
 *
 * tools/graph-compare.mjs renders the same graphs in Chrome and compares.
 */
import { readFileSync } from 'fs';
import { randomItems, measure } from '../nn/graph/compare.js';

const a = scriptArgs.slice(1);
const items = a[0] == '--file' ? JSON.parse(readFileSync(a[1], 'utf8')) : randomItems(+(a[0] ?? 50), +(a[1] ?? 1));

console.log(JSON.stringify(await measure(items)));
