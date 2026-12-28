## 2026-12-03 03:18 - roman

> ask me the open questions?

## 2026-12-03 04:09 - roman

> let's implement the shim for  onnxruntime-web

## 2026-12-03 21:56 - roman

> Track the work in blume

## 2026-12-03 23:41 - roman

> add native Session.create next

## 2026-12-03 23:41 - roman

> about the PR stuff: i never make a PR, because i am sole developer of my projects, i just push to the 'main' branch...

## 2026-12-04 01:10 - roman

> move all from docs/ to doc/

## 2026-12-04 01:11 - roman

> show me all about the model that adjusts synth parameters to achieve a wanted sound..

## 2026-12-04 01:11 - roman

> is the "inverse synth" already documented somewhere?

## 2026-12-04 01:13 - roman

> let's make a dedicated file for the design/specification/implementation of "Inverse synth" model in doc/models/

## 2026-12-04 01:13 - roman

> remove redundant info about it from the other documents

## 2026-12-04 01:23 - roman

> we have 2 different organ synths i want to be able to use with the "inverse synth" model: ~/Sources/glassloom/app/synth/keys*.js ~/Sources/quickjs/qjs-sound/third_party/stk/src/BeeThree.cpp
>  currently we don't support WebAudio instruments yet...     we want to train and use the "inverse synth" on command-line (qjs-sound-lab)  and also in the browser (requires the onnxruntime-web shim, the webassembly build of stk from qjs-sound - talk to the 'qjs-sound-2' session if necessary)

## 2026-12-04 01:28 - roman

> how could we get sustain levels and the twozero feedback gain out of the BeeThree?  why aren't they exposed? are the private/protected in the class?

## 2026-12-04 01:30 - roman

> so the idea with the setters is that we (respectively the JS binding) keeps a reference to the ADSR and TwoZero so we can query it later?

## 2026-12-04 01:34 - roman

> add the PROMPTS.md rule from ~/Sources//glassloom/CLAUDE.md to this ./CLAUDE.md

## 2026-12-04 04:05 - roman

> record the current progress (ChangeLog and doc/)  and remaining tasks in TODO.md


## 2026-12-04 08:00 - roman

> continue with step 1 of the browser page

## 2026-12-04 08:10 - roman

> yes, run the self-test with 200

## 2026-12-04 09:00 - roman

> commit and push, then option (a)

## 2026-12-04 09:40 - roman

> do  Case 4: determinism test

## 2026-12-04 10:10 - roman

> record all pending tasks, update TODO.md and doc/


## 2026-12-04 13:08 - roman

> some synths (organ you told me?) don't give the same output in labsound/qjsm and browser/webaudio.... please coordinate with the 'glassloom' and 'qjs-sound' sessions to fix this

## 2026-12-04 13:50 - roman

> could we also train a model that is given a sound waveform, and from it, it would infer which building blocks are needed to synthesize that sound (either generic declarative dsp formulas, faust-dsp, or webaudio/stk/sndobj classes)

## 2026-12-04 14:10 - roman

> start on Case 8 step 1: the block grammar and interpreter

## 2026-12-04 15:20 - roman

> record all pending tasks to TODO.md , update doc/, record everything else

## 2026-12-04 15:50 - roman

> do we have and can we train models that either compose and accompaniment matching or answering a melody or the other way 'round (and musical "inpainting")? training data will me MIDI files that play to multiple MIDI channels..

## 2026-12-04 15:55 - roman

> record the idea

## 2026-12-04 16:10 - roman

> do we already have means to extract musical information from MIDI files, or put musical information (from models) back into a MIDI file?

## 2026-12-10 00:00 - roman

> the line assigning functions to globalThis doesn't seem to be in effect in ort-shell:   lab/lab.js:92:Object.assign(globalThis, { hf, image, audio, tasks, trace: tracing.trace, saveSvg: tracing.saveSvg, Model, openModel, stats, topK, softmax, find, fetchModel, info, probe, help });

## 2026-12-10 00:00 - roman

> in the plain qjsm shell an assignment like this works, make it also work in ort-shell: m = openModel('models/mispeech--ced-tiny/model.onnx')

## 2026-12-17 00:00 - roman

> Handoff for qjs-ort (MASTER session): enforce the ort-imgproc / opencv-imgproc / wild-beauty ownership split with both slave sessions, commit and push ort-imgproc serve mode, verify installed serve and WB_ORT_PROVIDER=auto (CUDA with CPU fallback), keep only measured facts, and finish the AI Lounge bundle in /tmp/ailounge-post-qjs-ort/ (3-panel before/during/after composite, secret scan, update fact-sheet.md, captions.md, post.md).

## 2026-12-17 00:30 - roman

> Handoff (MASTER, after /clear): (1) make the default models dir resolve RMBG-1.4 weights so ort-imgproc --quality normal runs RMBG-1.4 with no env vars, verify, record as MEASURED; (2) replace the hibiscus screenshots in the AI Lounge bundle with one of the user's own collage artworks (Chlini Wunder / Himmelgüegeli mit 6 Pünktli), coordinate with wild-beauty, rebuild the 3-panel composite and result, secret scan, fix stale lines in fact-sheet/captions/post; (3) then continue autonomously on open qjs-ort items (RMBG-2.0 SIGTERM exit 143, automated serve test, RMBG-2.0 cleanup), verify with installed binaries, MEASURED numbers only, commit and push with GNU ChangeLog, explicit git add, no trailers.

## 2026-12-22 20:27 - roman

> i want to train a module that runs in onnxruntime or preferrably an even simpler inference engine within a JS SDL2 game.... the model should make the arrangement resp. chooses the music during a game... i don't know yet what the input will be... but the output will be choosing from MIDI sequences (with awareness which instruments they play and what the musical content is) and/or it will sequence some incidentary MIDI itself...i want it a bit like LucasArts Monkey Island 2, where the sound is very variable and changes with the situation

## 2026-12-22 20:35 - roman

> talk to the session 'paco-paco' so you got an idea about the game... then ask me questions and propose the best possible way for a dynamic sound engine using a neural net

## 2026-12-22 21:10 - roman

> music should variate in tempo, layers only; layering first, workshop and race, go ahead
## 2026-12-22 21:20 - roman

> commit and pu sh this

## 2026-12-22 21:30 - roman

> record the current work/context in a file doc/GAME-MUSIC-ENGINE.md

## 2026-12-22 21:35 - roman

> commit and push it

## 2026-12-22 21:40 - roman

> listen to the demo and tell me how it sounds

## 2026-12-25 16:23 - Roman Senn

> (relayed by the qjs-sound session) add two example scripts to qjs-ort, usable on the command line, for (1) unmasking
> narration from music and (2) piano transcription, using the same two models we just ran with PyTorch (htdemucs_ft from
> demucs 4.1.0; ByteDance high-resolution piano transcription, piano_transcription_inference 0.0.6). Check the model
> licences before anything is committed or redistributed, and don't commit the weights.

## 2026-12-25 17:10 - Roman Senn

> (relayed by the qjs-sound session) the model weights could be downloaded by the ort-shell, rather than committed. For
> the transcriber, the source is Zenodo record 4034264 (verify the md5 given before). That is the PyTorch checkpoint; an
> ONNX version would still need converting or hosting. htdemucs_ft weights are what demucs fetches through
> get_model('htdemucs_ft').

## 2026-12-27 16:09 - Roman Senn

> update documentation, TODO and ChangeLog, then commit and push

## 2026-12-27 22:00 - roman

> i want to profile/trace all lib/terminal* code (using phalanx TUI as test candidate) and see where the code path would profit from native C backing

## 2026-12-27 21:58 - roman

> Do rank 1 improvements

## 2026-12-27 23:30 - roman

> let's concentrate on identifying performance bottle-necks from phalanx through lib/terminal* to 'misc' and 'textcode' modules and other (quickjs-*.c)

## 2026-12-27 23:55 - roman

> what are you currently doing? record your progress, update documentation, ChangeLog, BUGS and TODO.md

## 2026-12-27 23:59 - roman

> finish the interrupted array test in the app

## 2026-12-28 01:28 - roman

> [Image #2] fix that error on the .search command

## 2026-12-28 01:31 - roman

> also the last 2 commands here [Image #3] must work

## 2026-12-28 01:35 - roman

> ort-shell should support all the .directives ([Image #4]) that make sense on the command line

## 2026-12-28 01:45 - roman

> commit and push all
