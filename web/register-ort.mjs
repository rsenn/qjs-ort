/* node --import ./web/register-ort.mjs script.mjs: lets a script written for qjsm (import ... from 'ort') run on the shim */
import { register } from 'node:module';

register('./ort-hooks.mjs', import.meta.url);
