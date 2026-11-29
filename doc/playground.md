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

## The protocol

One WebSocket. Text frames are JSON control, binary frames are files and pictures. Every request has a number `id`
that the answers repeat.

| Direction | Frame | Content |
|---|---|---|
| page to server | text | `{ id, op: 'tasks' }` answered by `{ id, ort, providers, downloads, limits, tasks: [{ key, title, accepts }] }` |
| page to server | text | `{ id, op: 'models' }` answered by `{ id, models: [{ key, repo, file, about, size, curated, kinds, code }] }` |
| page to server | text | `{ id, op: 'search', q, task }` answered by `{ id, hits: [{ repo, url, file, size, about, downloads, installed }] }` |
| page to server | text | `{ id, op: 'get', repo, file }`, progress `{ id, status: 'checking' \| 'downloading' }`, then `{ id, model }` |
| page to server | binary | `uint32le n`, `n` bytes of JSON `{ id, task, models: [key, ...], options }`, then the file |
| server to page | text | `{ id, status: 'queued' }`, then per model `{ id, model, status: 'loading' \| 'running' }` |
| server to page | binary | `uint32le n`, JSON `{ id, model, kind: 'png' }`, then the overlay PNG (cut-out only), before its result |
| server to page | text | per model `{ id, model, result, ms }` or `{ id, model, error }`; at the end `{ id, done: true, ms }` |

A `result` is `{ kind: 'classes', items: [{ label, p }] }` or `{ kind: 'mask', width, height, paths, svg }`. A model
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
- a job runs synchronously in the server's event loop (0.1 to 1.3 s), so one visitor's job delays another's;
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
sudo sh deploy/install.sh stub                             # nginx: port 80 only, for the acme challenge
~/.acme.sh/acme.sh --issue -d ort.transistorisiert.ch -w /var/www/html     # as yourself
sudo sh deploy/install.sh full                             # nginx: https and the WebSocket proxy
sh deploy/install.sh status                                # what is in place
```

Checks: `curl -s http://127.0.0.1:8780/health`, `tail -f /var/service/ort-playground/log/main/current`,
`node tests/playground-browser.mjs https://ort.transistorisiert.ch/` (a headless Chrome clicks through all three
tasks). `acme.sh` renews the certificate by itself; nginx needs a reload to pick it up, as for the other hosts.

## Tests

| Test | What |
|---|---|
| `tests/playground-test.js` | the protocol over a real WebSocket: models, sweeps of all three tasks, the PNG frame, refusals, Hub search and adding a model (needs network) |
| `tests/playground-limits.mjs` | uploads of 1, 7.5 and 9 MB (run with node: the qjsm WebSocket client cannot send 3 MB or more, see `BUGS`) |
| `tests/playground-browser.mjs` | the page in headless Chrome: connects, sweeps on all three tasks, copy, search and add, offline state |

Start a server first (`qjsm lab/playground/server.js --port 18780 --local`), then run each against it.
