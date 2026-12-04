# ort browser shim on onnxruntime-web

## Outcome
The qjs-ort JS API (Session, Tensor) runs in the browser through a pure JS ES module on top of onnxruntime-web,
selected by an import map, so one script can run on native qjsm and in the browser.

## Acceptance checks
- The shim's Tensor and Session behave as documented, errors included — unit: web/shim-test.mjs `#shim-unit`
- An import-map page loads the shim and runs a model in a real browser — manual `#browser-page`

## Approach
`web/ort-web.mjs` wraps onnxruntime-web. Same classes and checks as the native module. `Session.create()` and
`run()` are async (the browser cannot load a model synchronously), providers are the web backends (wasm, webgpu,
webnn, cpu means wasm). The page maps the bare name `ort` to the shim.

## Decisions
- The browser does not compile the C binding through js-engines' emscripten wrap (decision relayed 2026-12-03).
- API surface: Session + Tensor core first. run() async in the shim only. Selection through an import map, no
  package exports condition for now.

## Tasks
### Plan
- [x] Decide surface, async run and selection with the user `#decisions`
### Build
- [x] Write web/ort-web.mjs `#shim`
- [x] Document it in doc/web.md, ChangeLog, TODO.md `#docs`
- [x] Native Session.create() so one script awaits it on both runtimes `#native-create`
### Test
- [x] Node test web/shim-test.mjs, 35 checks `#node-test`
- [x] Headless Chrome page web/browser-test.html `#chrome-test`
- [x] tests/session-create-test.js on qjsm and on node against the shim, leak diff equal `#create-test`
