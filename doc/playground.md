# The playground

A web page where you pick a task, drop a picture or a sound and see what a model says. The page is a thin client:
it sends the file over one WebSocket to `ort-playground`, a QuickJS script that runs the models with the
[`ort`](native/ort.md) module and the [lab](lab.md) presets, and shows the answer. Nothing runs in the browser
except drawing, and the server keeps nothing it was sent.

| Task | Model | What you get |
|---|---|---|
| Name what is in a picture | MobileNetV2 (13 MB, 1000 ImageNet classes) | the five likeliest names with percentages |
| Cut out the foreground | U-2-Netp (4 MB) | the mask as an overlay PNG and as traced SVG paths |
| Tag a sound | CED-tiny (6 MB, 527 AudioSet tags) | the five likeliest tags for the first 10 seconds |

The page also offers **Copy as qjsm script**: the same task as lab code for your own machine.

## Run it on your machine

```sh
ort-playground                       # or: qjsm lab/playground/server.js
# open http://localhost:8780
```

The first start downloads the three models into `models/` (about 25 MB). The server serves `play.html` itself and
listens on `127.0.0.1`; `--port`, `--host`, `--models DIR`, `--tmp DIR`, `--config FILE` change that, `--local` skips
the `Origin` check.

## The protocol

One WebSocket. Text frames are JSON control, binary frames are files and pictures. Every request has a number `id`
that the answers repeat.

| Direction | Frame | Content |
|---|---|---|
| page to server | text | `{ "id": 1, "op": "tasks" }` |
| server to page | text | `{ "id": 1, "ort": "1.32.0", "limits": {...}, "tasks": [{ "key", "title", "accepts", "about", "code" }] }` |
| page to server | binary | `uint32le n`, `n` bytes of JSON `{ "id", "task", "options" }`, then the file |
| server to page | text | `{ "id", "status": "queued" \| "loading" \| "running" }` while it works |
| server to page | binary | `uint32le n`, JSON `{ "id", "kind": "png" }`, then the overlay PNG (cut-out only) |
| server to page | text | `{ "id", "result": {...}, "ms" }` at the end, or `{ "id", "error": "..." }` |

A `result` is `{ kind: 'classes', items: [{ label, p }] }` or `{ kind: 'mask', width, height, paths, svg }`.
The task list lives in `lab/playground/playground.json` (task, Hub repository, file, limits, allowed origins), so a
new task needs no change to the page. Only those models run: a request cannot name a model or a URL.

## Limits and safety

The server decodes files from strangers with OpenCV and libsndfile, so it is built to be boring:

- uploads up to 8 MB, pictures up to 25 megapixels (`OPENCV_IO_MAX_IMAGE_PIXELS` stops larger ones before they are
  allocated), scaled to 1024 px on the long side; the page scales pictures down before it uploads;
- one job at a time per connection, at most 6 waiting overall, 20 jobs per address and minute, and nginx adds
  5 requests a second per address and 6 connections;
- the `Origin` of a browser connection must be one of `config.origins` (the Pages site and the public host);
- uploads go to a private temp directory and are deleted when the job ends;
- a job runs synchronously in the server's event loop (0.1 to 1.3 s), so one visitor's job delays another's;
- models use two threads each, BLAS and OpenCV two.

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
| `tests/playground-test.js` | the protocol over a real WebSocket: tasks, all three jobs, the PNG frame, refusals |
| `tests/playground-limits.mjs` | uploads of 1, 7.5 and 9 MB (run with node: the qjsm WebSocket client cannot send 3 MB or more, see `BUGS`) |
| `tests/playground-browser.mjs` | the page in headless Chrome: connects, three tasks, results, copy, offline state |

Start a server first (`qjsm lab/playground/server.js --port 18780 --local`), then run each against it.
