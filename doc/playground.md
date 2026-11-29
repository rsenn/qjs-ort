# The playground

A web page where you pick a task, pick one model or several, drop a picture or a sound and compare what the
models say. The page is a thin client: it sends the file over one WebSocket to `ort-playground`, a QuickJS script
that runs the models with the [`ort`](native/ort.md) module and the [lab](lab.md) presets, and shows the answers
side by side. Nothing runs in the browser except drawing, and the server keeps nothing it was sent.

| Task | Built-in models | What you get |
|---|---|---|
| Name what is in a picture | MobileNetV2, ResNet-18 (ImageNet, 1000 classes) | the five likeliest names with percentages |
| Cut out the foreground | U-2-Netp | the mask as an overlay PNG and as traced SVG paths |
| Tag a sound | CED-tiny, CED-mini (527 AudioSet tags) | the five likeliest tags for the first 10 seconds |

Two more tasks, **music**, appear when the server has their models (see [Music](#music)):

| Task | Models | What you get |
|---|---|---|
| Make music (MIDI) | `skytnt/midi-model-tv2o-medium` (Hugging Face, 940 MB) | instruments in, or a `.mid` to continue: a rendered `.wav` to play and the `.mid` to download |
| Find the synth settings of a note | `own/synth-params` (our own, trained here, 1.4 MB) | the 18 parameters of the STK patch, the note rendered with them to compare by ear, and the distance in dB |

- **Sweep**: tick up to four models and the same file goes through each of them; every model gets a result card
  with its own time, so you see the answers and the speed next to each other. "Run again" repeats the file with
  other models.
- **Find more models**: a search box asks the Hugging Face Hub for models of the task (up to 100 MB, fp32,
  no external weight files). "Add" downloads one to the server, checks that it looks like a picture classifier,
  a cut-out model or a sound tagger (from its inputs, outputs and labels), and offers it in the list.
- **Copy as qjsm script**: the same model and task as lab code for your own machine.

## Run it on your machine

```sh
ort-playground                       # or: qjsm lab/playground/server.js
# open http://localhost:8780
```

The first start downloads the three models into `models/` (about 25 MB). The server serves `play.html` itself and
listens on `127.0.0.1`; `--port`, `--host`, `--models DIR`, `--tmp DIR`, `--config FILE` change that, `--local` skips
the `Origin` check, `--help` lists them.

## Music

The two music tasks are `optional` in `playground.json`: the server offers one only when a model for it is there, and
a server without `fluidsynth`, `stk.so` or `aubio.so` just does not offer them (the log says why).

- **Compose** runs [`lab/midi-model.js`](midi-model.md) in the server. The model files (940 MB) are not fetched at
  start: they are used when they are already in `models/skytnt--midi-model-tv2o-medium/`, or `ort-playground --music`
  downloads them. On the public host `sudo sh deploy/install.sh music` copies a checkout's download into the service
  (no second 940 MB fetch) and restarts it; a job of 100 events took about 10 s there under the 3 GB data limit. The visitor ticks instruments and drums, tempo, number of events (up to `limits.maxEvents`, 128,
  about 15 s of music), seed and temperature, or drops a `.mid` file (up to `maxMidiKB`, 256 KB and
  `maxMidiNotes`, 400 notes) that the model continues with the instruments of the file. The server steps the model one
  event at a time and gives its event loop a turn between events, so other visitors and `/health` stay responsive
  during the 5 to 15 s of a job (checked: `/health` answers in 0.2 s while 100 events are made); progress comes as
  `{ id, model, status: 'running', detail: 'composing 12/128' }`. The `.wav` is rendered at 22.05 kHz.
- **Match** runs `nn/synths/match.js` (the core of `tools/match-synth.js`): the first 3 s of the upload are cut at the
  first sound, the pitch is found with aubio, the model predicts the parameters and the patch is rendered with them.
  It matches single notes, about 2 s on the first call (the model is pure JS), no search around the guess here.
- **Our own models** are listed in `playground.json` (`"runner": "synth-params", "weights": "out/synth-params.nnw"`,
  the path from the working directory or the install) and shown with an "our own" tag. An entry with only
  `"weights": "x.onnx"` registers an ONNX model of ours like a downloaded one. The shell's `lab/mine.json` is not read:
  its steps are shell commands and a web server must not run those.
- **From Hugging Face**: the composer above, curated because it is two files and over the size limit for visitors'
  additions; the sound tagger task already takes any audio-classification model, including music taggers, through
  "Find more models".

## The protocol

One WebSocket. Text frames are JSON control, binary frames are files and pictures. Every request has a number `id`
that the answers repeat.

| Direction | Frame | Content |
|---|---|---|
| page to server | text | `{ id, op: 'tasks' }` answered by `{ id, ort, providers, downloads, limits, tasks: [{ key, title, accepts, optional, searchable }] }` |
| page to server | text | `{ id, op: 'models' }` answered by `{ id, models: [{ key, repo, file, about, size, curated, kinds, code }] }` |
| page to server | text | `{ id, op: 'search', q, task }` answered by `{ id, hits: [{ repo, url, file, size, about, downloads, installed }] }` |
| page to server | text | `{ id, op: 'get', repo, file }`, progress `{ id, status: 'checking' \| 'downloading' }`, then `{ id, model }` |
| page to server | binary | `uint32le n`, `n` bytes of JSON `{ id, task, models: [key, ...], options }`, then the file |
| server to page | text | `{ id, status: 'queued' }`, then per model `{ id, model, status: 'loading' \| 'running' }` |
| server to page | binary | `uint32le n`, JSON `{ id, model, kind, mime? }`, then the file, before the result: `png` (cut-out overlay), `audio` (`audio/wav`) and `midi` (`audio/midi`) for the music tasks |
| server to page | text | per model `{ id, model, result, ms }` or `{ id, model, error }`; at the end `{ id, done: true, ms }` |

A `result` is `{ kind: 'classes', items: [{ label, p }] }`, `{ kind: 'mask', width, height, paths, svg }`, `{ kind: 'music', events, fromFile, notes, beats, seconds }` or `{ kind: 'synth', synth, midi, trained, distance, params: [{ name, value, unit }] }`. A compose job may have no file: the frame then ends after the JSON. A model
is identified by its `key`, `repo:file`. A model that fails does not stop the others in the sweep. The curated
models and tasks live in `lab/playground/playground.json`, so a new built-in needs no change to the page.

## Limits and safety

The server decodes files from strangers with OpenCV and libsndfile, so it is built to be boring:

- uploads up to 8 MB, pictures up to 25 megapixels (`OPENCV_IO_MAX_IMAGE_PIXELS` stops larger ones before they are
  allocated), scaled to 1024 px on the long side; the page scales pictures down before it uploads;
- one job at a time per connection, at most 4 models per job, at most 6 jobs waiting overall, 20 jobs per address
  and minute, and nginx adds
  5 requests a second per address and 6 connections;
- adding a model: only `huggingface.co` repositories (`owner/name`) and `.onnx` files can be named, no models with
  external weight files, up to 100 MB each, at most 2 GB of added models on disk (the least recently used are
  deleted first), 8 downloads per address and hour, 12 searches per address and minute; a model that is not a
  classifier, cut-out or tagger is deleted again; at most 3 added models stay in memory;
  an ONNX file is a graph of operators, not a program, but it is parsed by ONNX Runtime: the server runs as an
  unprivileged user with a memory limit for that reason;
- the `Origin` of a browser connection must be one of `config.origins` (the Pages site and the public host);
- uploads go to a private temp directory and are deleted when the job ends;
- a picture, sound or match job runs synchronously in the server's event loop (0.1 to 2 s), so one visitor's job delays another's; a compose job yields between events;
- music options are clamped (events, tempo, seed, temperature, at most 6 instruments), an uploaded MIDI file must start with `MThd`, its chunk lengths are clamped to the file, and rendered files live in the temp directory only until they are sent;
- models use two threads each, BLAS and OpenCV two; added models are shared by everyone on the server.

## The public instance

`https://ort.transistorisiert.ch/`, on the host that already serves the other `*.transistorisiert.ch` sites: nginx
terminates TLS (certificate from `acme.sh` into `~/.acme.sh/ort.transistorisiert.ch_ecc/`), proxies the page and the
WebSocket to `127.0.0.1:8780`, and a runit service runs the server as its own unprivileged user `ortplay` with
limits (3 GB data, 256 files, 256 threads) and its own data directory `/var/lib/ort-playground`. The code is the
cmake install, so the service cannot read anyone's home.

`deploy/` has everything, `deploy/install.sh` does the root part in steps (each can be run again):

```sh
cmake --build build/x86_64-linux-debug
sudo cmake --install build/x86_64-linux-debug              # bin/ort-playground and share/qjs-ort
sudo sh deploy/install.sh service                          # user ortplay, runit service, models download
sudo sh deploy/install.sh music [DIR]                      # the MIDI composer: copy models/skytnt--... into the service
sudo sh deploy/install.sh stub                             # nginx: port 80 only, for the acme challenge
~/.acme.sh/acme.sh --issue -d ort.transistorisiert.ch -w /var/www/html     # as yourself
sudo sh deploy/install.sh full                             # nginx: https and the WebSocket proxy
sh deploy/install.sh status                                # what is in place
```

The service user must be able to read everything the server loads: when `opencv.so` is reinstalled with a RUNPATH into a
directory that is not world-readable (e.g. `/mnt/data/opt/opencv-5.1.0-x86_64`, needs `o+rx`), the server dies at start
with `could not load module '.../opencv.so'` in the log and nginx answers 502.

Checks: `curl -s http://127.0.0.1:8780/health`, `tail -f /var/service/ort-playground/log/main/current`,
`node tests/playground-browser.mjs https://ort.transistorisiert.ch/` (a headless Chrome clicks through the tasks). `acme.sh` renews the certificate by itself; nginx needs a reload to pick it up, as for the other hosts.

## Tests

| Test | What |
|---|---|
| `tests/playground-test.js` | the protocol over a real WebSocket: models, sweeps of all three tasks, the PNG frame, refusals, Hub search and adding a model (needs network) |
| `tests/playground-limits.mjs` | uploads of 1, 7.5 and 9 MB (run with node: the qjsm WebSocket client cannot send 3 MB or more, see `BUGS`) |
| `tests/playground-music-test.js` (`QUICKJS_MODULE_PATH` must include `/usr/local/lib/quickjs`, where `fetch.js` lives) | the music tasks over WebSocket: match a note, compose 12 events with progress while it runs, continue a MIDI file, a forged MIDI, refusals (a task the server does not offer is skipped) |
| `tests/playground-browser.mjs` | the page in headless Chrome: connects, sweeps on all three tasks, the music tasks when offered, copy, search and add, offline state |

Start a server first (`qjsm lab/playground/server.js --port 18780 --local`), then run each against it.
