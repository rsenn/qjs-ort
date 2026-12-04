/*
 * engine-blocks.js - run the building blocks of the glassloom organ on labsound and print JSON.
 *
 *   QUICKJS_MODULE_PATH=/usr/local/lib/x86_64-linux-gnu/quickjs qjsm tools/engine-blocks.js [hz]
 *
 * tools/engine-blocks.mjs runs the same blocks in Chrome and prints the differences.
 */
import { OfflineAudioContext } from 'labsound';
import { runBlocks } from './engine-blocks-core.js';

console.log(JSON.stringify(await runBlocks(OfflineAudioContext, +(scriptArgs[1] ?? 440))));
