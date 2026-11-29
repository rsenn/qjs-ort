// shell-test.js - tab completion of lab/ort-shell.js (run from the project root)

import { complete } from '../lab/ort-shell.js';

let failed = 0;
const check = (name, ok) => {
  console.log(ok ? 'ok  ' : 'FAIL', name);
  if(!ok) failed++;
};
const hits = line => complete(line)[0];

check('directive names', hits('.sou').join() == '.sound,.source');
check('.source lists the example scripts', ['music', 'edge-detection', 'try-ced-tiny'].every(n => hits('.source ').includes(n)));
check('.source m: a script and a directory', hits('.source mu').join() == 'music');
check('.source lab/hf-s completes the directory', hits('.source lab/hf-s').join() == 'lab/hf-scripts/');
check('relative paths: ./to', hits('.source ./to').join() == './tools/');
check('.sound completes files', hits('.sound lab/audi').join() == 'lab/audio.js');
check('the replaced part is the typed word', complete('.source lab/hf-s')[1] == 'lab/hf-s');
check('other directives get none', hits('.files x').length == 0);

console.log(failed ? `${failed} failed` : 'all passed');
process.exit(failed ? 1 : 0);
