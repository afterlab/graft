# Lane media — notes

Owned by the media lane (see [PLAN.md](../PLAN.md) §3 and [control-media-plan.md](control-media-plan.md)): `python/plugins/leaxer-media`
(plugin `leaxer.media`). Each package agent appends one section: what was built, evidence under
`$LEAXER_EVIDENCE_DIR/<package>/`, deviations, inbox requests handled, open items.

## MD1 — Plugin skeleton, ffmpeg layer, video and audio nodes (2026-12-12)

**Built** (`python/plugins/leaxer-media/`; manifest generated with `python -m leaxer build-manifest`, 6 nodes, and
`cargo xtask check-manifest` accepts it; `cargo build --workspace` passes):

- `pyproject.toml`: `[tool.leaxer]` name `leaxer.media`, requires `leaxer.core ^0.1`, environment group `torch`; dependencies
  torch, numpy, pillow; optional extra `ffmpeg` (`imageio-ffmpeg`); `uv.lock`.
- `ffmpeg.py` (contract §7): discovery (`LEAXER_FFMPEG` / `LEAXER_FFPROBE`, then PATH incl. `.exe`, then the optional
  imageio-ffmpeg binary, ffprobe next to ffmpeg; logged once with its version; missing = `UserError` naming the `[media]`
  config key and the environment variable). Argument vectors only, `-nostdin -hide_banner -loglevel error`, input paths
  passed as `file:` URLs after `-i` with a `file,pipe` protocol whitelist (a name starting with `-`, `pipe:`, `http:` or
  `concat:` is never an option or protocol), stderr in a temp file (a pipe cannot fill up), tail reported on failure.
  Windows: `CREATE_NO_WINDOW`, `long_path` (\\?\ form beyond 240 characters, UNC aware). ffprobe JSON, bounded to 4 MiB,
  sides checked against 16384, rotation honoured. A watchdog thread kills the child as soon as `ctx.cancelled` is set, so a
  blocked pipe read or write returns at once; `ctx.check_cancelled()` runs between chunks.
- `video_io.py`: rgb24 decode pipe (start / count / every_nth through a `select` filter, resize via `scale` lanczos,
  forced fps via `fps`), memory guard (float32 batch budget, default 6144 MB, `LEAXER_MEDIA_MEMORY_MB`; the message names
  `every_nth`, `frame_count`, `resize`; also enforced while streaming when the frame count was unknown), rgb24 encode pipe
  with codec choice (h264, h265, vp9, av1 with fallbacks; an explicit codec the build lacks is an error; an impossible
  container/codec pair is an error), quality to CRF per §5.2, even-size padding, `+faststart`, audio muxed (AAC in mp4, Opus
  in webm), cut to the video length and padded with silence when shorter.
- `audio_io.py`: lossless FLAC extract of a time range, silent track, transcode (flac, wav, mp3 VBR, opus in ogg), the rule
  deciding which files a viewer can play as they are.
- Nodes (`video_nodes.py`, `audio_nodes.py`; shared helpers in `common.py`, output paths in `sinks.py`, which reuses the core
  SaveImage prefix and numbering rules): `media/LoadVideo`, `SaveVideo`, `PreviewVideo` (mp4 H.264 CRF 20, webm VP9 fallback,
  poster PNG at most 512 px in `meta.poster`), `LoadAudio` (untrimmed audio passes through unchanged, trimmed becomes FLAC in
  temp), `SaveAudio`, `PreviewAudio` (wav, flac, mp3, ogg vorbis copied, anything else to FLAC). Ports as contract §4.4.
  Every emitted file carries the §5.1 meta keys (`mime`, `width`, `height`, `fps`, `frames`, `duration_ms`, `sample_rate`,
  `channels`, `has_audio`, `codec`, `role`, `poster`).
- `gate.py`: dev tooling that runs the nodes through the worker's own in-process node host (`leaxer_core.image.gate_host`,
  as lane nodes-image does) and writes the evidence. CPU only; the nodes never import it.

**Evidence** (`$LEAXER_EVIDENCE_DIR/MD1/`; the images were opened and looked at):

- `gate.log` — the whole gate: every case below with timings, ffprobe summaries and printed values.
- `source-clip.mp4` — the test clip: 6 s, 640x360, 24 fps, frames from an earlier render sequence with a pan, plus a generated tone track.
- `loadvideo-contact-sheet.png` — LoadVideo with no range, start 24 / count 6, start 12 / count 6 / every 6th, every 12th + to_width 320,
  to_size 200x0 (aspect kept) + every 36th, force_fps 12 + every 6th; the log prints fps, frame count and audio length of each
  (for example every 6th: 4.0 fps, audio 1.5 s) and that `start 12, nth 6` equals `full[12::6]` bit for bit.
- `ffprobe-mp4-q40.json`, `-mp4-q90.json`, `-webm-q40.json`, `-webm-q90.json` and `saved-*-frames.png` (frames at 0.5, 3.0, 5.5 s
  re-extracted from the saved files) — mp4 279,518 B (q40) vs 792,722 B (q90), webm 272,580 B vs 538,675 B; the
  q40 frames are visibly softer than q90.
- `audio-waveforms.png` — source track, mp4 with 3 s video + 6 s audio (cut to 3.00 s), mp4 with 1 s audio padded with silence
  to 3.00 s, webm (Opus) cut to 3.0 s; the ffprobe lines are in `gate.log`.
- `audio-trim-waveforms.png` — LoadAudio trims; log lines: trim 1.5 + 2.0 gives 2.000 s, trim of a trim, untrimmed wav passed
  through unchanged; SaveAudio flac / wav / mp3 q40 and q95 (9,697 B / 12,228 B) / opus q40 and q95 (28,259 B / 52,588 B) with
  ffprobe; PreviewAudio wav and mp3 copied, opus and m4a converted to FLAC.
- `preview-poster.png` and the PreviewVideo meta (poster path, role `preview`, 512x288 poster).
- Extra save cases in the log: h265 mp4, AV1 in mp4 and webm, yuv444p, odd 639x359 padded to 640x360, impossible codec/container
  pairs refused, hostile prefixes reduced to a plain name inside the output folder, no-audio source giving a silent
  track with `has_audio` false, memory guard refusal, start past the end refused.
- `missing-run/` + the `no ffmpeg` section of `gate.log` — PATH emptied and the environment keys unset: the error names the `[media]` key
  and the variable; also PATH with only ffprobe, and a `LEAXER_FFMPEG` pointing at a missing file.
- Cancel section of `gate.log` — a 1920x1080 H.265 encode is cancelled after 4 s: before none, during one ffmpeg child, the
  cancel was acknowledged after 0.22 s, afterwards no ffmpeg child and no partial file in the output folder.

**Deviations**

- The `video` and `audio` widgets are not in the SDK yet (`lx.w.video` / `lx.w.audio` absent), so `common.widget` falls back to
  the plain `file` widget with the extension list; it switches by itself when the SDK has them. `NodeSpec.view` is not used by this
  package (compare nodes are MD2).
- `FileValue.meta` does not cross the worker boundary yet, so the gate records it by wrapping `emit_file`; the printed meta is
  what the nodes pass.
- The gate imports `leaxer_core` from the plugin environment of another worktree, so it ran against that checkout of the core pack.

**Inbox handled** (loader request 2026-12-12 and the control note): LoadVideo and LoadAudio built as specified; LoadText is MD2;
inline previews are lane app-media.

**Open items / honest gaps**

- Not run: a GPU or latent-preview gate (none in this package); the app was not started, so no widget or viewer was exercised.
- webm files do not carry per-stream durations, so ffprobe shows the audio stream duration as 0 (container duration 6.008 s).
- No test on Windows; paths and flags are written for it (MD3 reviews every subprocess and path call).
- Sub-frame audio alignment of LoadVideo ranges is as accurate as ffmpeg's `-ss` on FLAC output; verified by length, not by sample.

## MD2: LoadText, mask and latent previews, compare nodes

**Built** (`python/plugins/leaxer-media/src/leaxer_media/`; manifest regenerated, now 11 nodes, `python -m leaxer check` clean):

- `text_nodes.py`: `media/LoadText` per contract section 4.4. File text (BOM-aware `auto`, then UTF-8, then Latin-1; forced encodings fail with the byte
  position; 8 MiB cap) followed after a newline by the pasted text; neither given is an `input.required` error naming both `file` and `text`. `lines` drops
  comment lines (first non-blank characters equal the prefix, empty prefix keeps them) and, with `skip_empty`, blank lines.
- `preview_nodes.py`: `media/PreviewMask` (mask = 8-bit grayscale PNG, role `mask`; overlay = the image with the tint colour `#RRGGBBAA` blended by mask x alpha,
  role `overlay`; a mask of another size is resized bilinearly to the image; batches pair by index, the shorter repeats its last item; overlay without an
  image is a clear error) and `media/PreviewLatent` (the worker's `leaxer_worker.preview.latent_rgb` with the core pack's `preview_matrices.json`, loaded through
  `load_matrices` when the host has not registered it, then PIL bilinear x8, role `latent_preview`, one PNG per batch item; no matrix for the architecture gives
  the worker's neutral structure-only fallback).
- `compare_nodes.py`: `media/CompareImages` (roles `compare_a`/`compare_b`, paired by index, the shorter batch repeats its last image, B not resized) and
  `media/CompareVideos` (both sides through the PreviewVideo encoder, `fps_b` 0 = `fps`, `audio_a`/`audio_b`, roles `compare_a`/`compare_b`). Both carry the node `view`
  of contract section 6 (`{"compare": {a, b, media, mode_input: "mode"}}`).
- `gate_md2.py`: dev tooling. Sections `text`, `video` (CPU), `core` (GPU, the core pack's nodes in their own process: two SDXL renders, the FLUX autoencoder,
  tensors to the scratch folder) and `gpu` (the media nodes on those tensors). The two plugins cannot share one in-process host because manifests are collected
  from one global declaration registry, hence the split.

**Evidence** (`$LEAXER_EVIDENCE_DIR/MD2/`; every image was opened and looked at):

- `gate-text-video.log`, `gate-gpu.log`: the printed outputs of the whole gate (LoadText cases with text and lines, file metas, ffprobe lines).
- LoadText: a real txt with comments, an indented comment, a blank and a whitespace-only line, in six option combinations; pasted text only; file plus pasted text;
  utf-16 (BOM) and Latin-1 files in `auto`; Latin-1 forced to utf-8 (error with byte position); neither input (error). All printed in `gate-text-video.log`.
- `preview-latent-sheet.png`: rows SDXL and FLUX, columns VAE decode, PreviewLatent, 50% blend. `preview-latent-sdxl.png`, `preview-latent-flux.png`,
  `vae-decode-*.png`: the single images. The SDXL latent is a 20-step sample; the FLUX latent is the FLUX autoencoder's encode of the second SDXL render (a real
  FLUX-space latent, but not a FLUX sample: no FLUX diffusion model was run in this package). Mean absolute colour difference preview vs decode
  (0..255): about 24 (SDXL) and 23 (FLUX).
- `preview-mask-sheet.png`, `preview-mask-*.png`, `preview-overlay-*.png`: a painted mask (soft ellipse plus the bright regions, not a detector output) on the SDXL
  render, as mask and overlay; a half-size mask resized onto the image with another colour; masks are mode L.
- `compare-images-sheet.png`, `compare-a-0.png`, `compare-b-0.png`: CompareImages for two seeds; the log prints roles and the batch-2-vs-1 repeat.
- `compare-videos-a.mp4`, `compare-videos-b.mp4`, `ffprobe-compare-a.json`, `-b.json`, `compare-videos-frames.png`: A is 640x360, 24 fps, 48 frames with the
  clip's audio (AAC); B is 320x180, 12 fps, 48 frames (4 s), no audio, darkened; metas and posters in the log; `fps_b` 0 reuses `fps` (second run in the log).

**Deviations**

- `lx.w.text_file` and `NodeSpec.view` are not in the SDK. LoadText uses the plain `file` widget with the extension list until `lx.w.text_file` exists (it
  switches by itself); the compare `view` is written into the declaration's spec directly (`compare_nodes.with_view`) and the manifest carries it. The Rust
  manifest types ignore the unknown key until the core lane adds `view`.
- `FileValue.meta` does not cross the worker boundary in the harness; the gate records it by wrapping `emit_file`, as in MD1.
- CompareVideos with `fps_b` below `fps` and equal frame counts gives B a longer duration (as intended: playback is by time).

**Inbox handled**: the loader request (Load Text) is done; Load Video and Load Audio were MD1. Appended a request to the nodes lane about the SDXL preview matrix.

**Open items / honest gaps**

- The SDXL preview colours are visibly off (the red kimono shows brown, the sky pale): the node applies the core pack's fitted SDXL matrix faithfully, so the fit is
  what to improve (request sent to nodes). The FLUX preview colours are close.
- No FLUX diffusion sample was run; the FLUX latent comes from an encode. The mask is painted, not from a detector.
- The app was not started: no compare viewer, `text_file` widget or mode switching was exercised.

## MD3: media through the engine, example graphs, Windows review

**Built**

- Merged lane/control, lane/core (twice), lane/mcp (the CLI), lane/nodes and lane/nodes-image into this branch. The generated core and detect manifests were
  regenerated after the merge, never hand-merged (the `modules` list of the core pack is the union of both sides).
- `uv.lock` of the media plugin re-locked so its pins no longer clash with the core pack (one transitive package was one patch version apart). Before this the
  environment planner gave the media plugin an environment of its own, in which `leaxer_core` (imported by the output helpers) did not exist, so every media node
  would have failed to import in a real worker. Now `leaxer env status` shows one shared environment for core, detect and media.
- Widgets adopted: `File<video/*>` uses `video {}`, `File<audio/*>` uses `audio {}`, LoadText uses `text_file {extensions}`; `common.widget` uses the SDK helper when it
  exists and otherwise writes the declaration dict itself (the SDK helpers `w.video`, `w.audio`, `w.text_file` are not in lane/workers yet; the core spec has the kinds).
  The compare views were already in the manifest (MD2). Manifest regenerated (11 nodes), `python -m leaxer check` clean.
- `ffmpeg.py`: `LEAXER_FFMPEG` / `LEAXER_FFPROBE` accept a quoted path and, on Windows, a path without `.exe`.
- Example graphs in `python/plugins/leaxer-media/examples/` (placeholder file and model names; paths are set per run with `--set`):
  `video-scale-save` (LoadVideo, ImageScale per frame, SaveVideo with the source audio, PreviewVideo), `sdxl-seed-compare` (one prompt, two seeds, CompareImages),
  `detect-mask-preview` (LoadImage, Detect, PreviewMask overlay), `loadtext-prompt-map` (LoadText lines into TextEncodeSDXL, Sampler, VAEDecode, PreviewImage by implicit list mapping).

**Evidence** (`$LEAXER_EVIDENCE_DIR/MD3/`; every image and the video frames were opened and looked at)

- `check-graph.txt`: `cargo xtask check-graph` per example (all four parse and resolve). `check-manifest.txt`: `cargo xtask check-manifest` on the media manifest (it prints
  the plugin, node count and hash; it does not print widgets). `manifest-widgets-views.txt`: the media widgets and compare views of the generated manifest per node
  (`video`, `audio`, `text_file`, two `compare` views). `views_demo.txt`: the core lane's registry example showing the same kinds resolved by the new Rust spec.
- `video/`: `leaxer run` of video-scale-save on the MD1 clip (48 frames from frame 0): `events.jsonl` (all engine events), `scaled_00001.mp4` with its sidecar manifest,
  `ffprobe-scaled.json` (h264 320x180 24 fps 48 frames, AAC audio 2.000 s), `frames.png` (frames 0, 24, 47 re-extracted; correct and scaled).
- `compare/`: `leaxer run` of sdxl-seed-compare (20 steps, 1024x1024, two seeds): `compare-a.png`, `compare-b.png`, `compare-sheet.png` (two different lighthouse renders), records in `events.jsonl`.
- `text/`: `leaxer run` of loadtext-prompt-map: pasted text with a comment line and a blank line gives three lines, three images (`line-*.png`, `text-lines-sheet.png`: lighthouse, market street,
  fox, each matching its prompt).
- `detect/`: `leaxer run` of detect-mask-preview: `input-fox.png`, `preview-mask-overlay.png` (the detector's face box tinted red over the image, as intended).
- `outputrecords.txt`: every OutputRecord of the four runs (mime, bytes, width, height, duration).

**Requirement checklist** (contract requirements of the group)

| Requirement | State |
|---|---|
| 3 previews: video, audio | PreviewVideo ran through the engine (temp mp4 recorded); PreviewAudio and SaveAudio were run in MD1 through the node host only, not through the engine in MD3. Inline display is lane app-media. |
| 3 previews: masks | PreviewMask overlay through the engine with a real detector mask (looked at). |
| 3 previews: latents | PreviewLatent: MD2 evidence only (node host, SDXL and FLUX latents); no engine run in MD3. |
| 3 previews: text, any value | core `PreviewText` / `PreviewAny` are Rust nodes of the core lane (merged, not exercised here). |
| 4 compare images | CompareImages through the engine (two records a and b, same size); the `compare` view is in the manifest. |
| 4 compare videos | CompareVideos: MD2 only (node host); not run through the engine. |
| 5 load/save video, load/save audio, Windows-aware | LoadVideo, ImageScale, SaveVideo (with source audio) through the engine; ffmpeg discovery and the Windows review below; LoadAudio and SaveAudio MD1 only. |
| 5 loader widgets and Load Text | manifest carries `video`, `audio`, `text_file`; the LoadText graph ran through the engine. App rendering is lane app-media / app. |

**Windows review** (nothing here was executed on Windows; this is a read-through of every call, with the verdict and what to test there)

| Call | Where | Review |
|---|---|---|
| ffmpeg / ffprobe discovery | `ffmpeg.find` | Order: `LEAXER_FFMPEG` / `LEAXER_FFPROBE` (the host fills them from `[media]`), `shutil.which` (honours PATHEXT, so `ffmpeg.exe`), the optional `imageio-ffmpeg` binary, ffprobe next to ffmpeg (`.exe` kept). A directory is completed with the tool name, a quoted value is unquoted, an extension-less value gets `.exe`. The result is cached per process: a changed setting needs a worker restart. |
| ffmpeg version probe | `ffmpeg._version` | `subprocess.run` with an argument vector, `CREATE_NO_WINDOW`, `stdin=DEVNULL`, timeout. No console window flashes. |
| every ffmpeg / ffprobe child | `ffmpeg.Proc` | `Popen` with an argument vector (no shell), `CREATE_NO_WINDOW`, stderr into an unnamed temp file (a full pipe cannot stall), pipes are binary (no newline translation). The cancel watchdog calls `kill()`, which is `TerminateProcess`; ffmpeg starts no children, so none are left. Writes to a dead child are caught as `OSError` (Windows reports EINVAL, not only EPIPE). |
| input and output paths | `ffmpeg.url`, `long_path` | Every path is passed as `file:<absolute path>` after `-i` or as the output, so a name starting with `-` is never an option and `pipe:`, `http:`, `concat:` names are plain files. At 240 characters or more the `\\?\` (or `\\?\UNC\`) form is used. Untested on Windows: ffmpeg's handling of `file:\\?\C:\...`; if it fails, drop the prefix for the output and rely on the host enabling long paths. No path is ever placed inside a filter graph (the drive-letter colon problem does not arise); the poster frame is written by Pillow. |
| temp outputs and file locking | `Proc.__exit__`, node `except` blocks | A failed or cancelled encode deletes its partial file only after the `with Proc` block ended (`kill`, `wait`, stdin/stdout closed), so ffmpeg no longer holds the handle and `unlink` works on Windows. Output files are created exclusively (`next_path`) and never overwritten. Preview files are new unique temp files; removing them while a viewer still has one open can fail on Windows (the host's cleanup must retry or skip). `PreviewAudio` copies with `shutil.copyfile` (read-only open of the source, no rename onto an existing file). |
| output folder and prefix | `sinks.output_path` | Uses the core prefix rules: no drive, no root, no `..`; trailing dots and spaces stripped. Not covered: a reserved device name used as a sub-folder segment (`CON`, `NUL`, `COM1`) is accepted by the helper and fails on Windows; reported to the owning lane. |
| memory budget env | `video_io` | `LEAXER_MEDIA_MEMORY_MB` read with `os.environ`; no platform code. |
| text files | `LoadText` | Opened in binary and decoded (BOM aware), so Windows newline conventions and UTF-16 files with BOM behave as on Linux. |
| encoding of paths | all | Python passes `str` paths; `CreateProcessW` carries Unicode. ffmpeg builds before 4.x had trouble with non-ASCII command lines; the plugin does not work around old builds. |

**Deviations**

- The `leaxer` binary used for the four engine runs was built before the second merge of lane/core (the commit that adds concrete mimes, `OutputRecord.meta` and `NodeOutputs`
  was merged afterwards). The records therefore show the declared pattern `video/*` and no width, height or duration for the video files, and no `node_outputs` event was seen.
- After that merge `cargo build --workspace` does not build here: `crates/leaxer-ipc/src/stub.rs` (lane mcp) builds an `OutputRecord` without the new `meta` field.
  Every other crate builds (`cargo build --workspace --exclude leaxer-ipc --exclude leaxer-mcp --exclude leaxer` passes; xtask, registry and the examples used above ran from it).
  Not edited here (not this lane's file); the exact one-line change is in the mcp inbox. Merging lane/core into lane/mcp has the same break.
- Even with a working binary, mimes and meta would not reach the engine yet: `leaxer_worker/values.py` still returns `meta={}` for file values and the SDK has no `w.video` /
  `w.audio` / `w.text_file` / `views` helpers (lane workers, request in its inbox from the control scoping; repeated below).
- The detector is a pickle model: the run used no `--approve`; it loaded through the detect plugin's restricted weights-only loader.
- Incident: running the core registry example `plugins` with the plugin folder as its argument replaced that folder's contents with its own fixture plugins (it writes
  fixtures into the folder it is given). It was caught before the commit landed and the folder restored from git; nothing of this lane was lost. The example should write to a scratch folder (inbox core).
- Examples carry no `interface` inputs; the file paths are placeholders replaced with `--set node:port=<json>` at run time.

**Inbox handled**: the loader request is complete (LoadVideo, LoadAudio, LoadText with their widgets in the manifest). Requests sent: mcp (the stub field), workers (file meta, SDK helpers,
re-run MD3 evidence), core (mapped output records), nodes-image (reserved Windows names), integration (shared build directory collisions).

**Open items / honest gaps**

- Re-run the four engine runs once the stub compiles and workers forward file meta: expected records `video/mp4` with width, height, duration, and `node_outputs` events.
- No engine run for CompareVideos, PreviewAudio, LoadAudio/SaveAudio, PreviewLatent (node-host evidence of MD1 and MD2 stands).
- With implicit list mapping the output records of a mapped preview node all have `index` 0 and arrive in completion order, not in list order (the text example shows lines 2, 3, 1).
- Nothing was run on Windows; the review above is by reading.
- The shared build directory is keyed so that worktrees with different sources reuse each other's artefacts: after another lane compiled, `cargo build` here picked up
  their `leaxer-types` (no `NodeView`) because their output was newer than my sources. Touching the sources forced a rebuild; the integration inbox has the note.

## MD3 gap pass (2026-12-12)

Closes the review gaps of MD3. Evidence in `$LEAXER_EVIDENCE_DIR/MD3/gap-pass/` (the old runs in `MD3/` stay as the record of the first pass; every image below was opened and looked at).

- **Build**: `cargo build --workspace` passes. Merged lane/core again (the first merge missed its gap-pass commits). Two real errors remained: `leaxer-ipc/src/stub.rs` built an `OutputRecord` without `meta`, and `leaxer/src/run_cmd.rs` did not match `RunEvent::NodeOutputs` (both fixed here, one line each, because the workspace could not build without them). The other errors the reviewer saw (`NodeSpec.view` missing, `type_node_consts` not found) were stale artefacts of the shared target directory: a crate compiled by another worktree was reused. `cargo clean -p leaxer-types -p leaxer-graph` cleared it.
- **Engine runs with the new binary** (built after the output-meta commits; `events.jsonl` of each run): all seven runs succeed and `node_outputs` events are present (video 2, compare-video 1, audio 2, compare 1, text 3, latent 2, detect 1). Records now carry the concrete mime: `video/mp4`, `audio/flac`, `image/png`. Image records carry width and height (1024x1024). `outputrecords.txt` lists every record.
- **Still missing, not this lane**: video and audio records have `width`, `height` and `duration_ms` null and no `meta`: the worker (lane workers, `leaxer_worker/values.py`) still drops `FileValue.meta` (see the open workers request). The engine side is proven by the image records and the mime; the media plugin already puts fps, frames, width, height, duration and sample rate into every `FileValue` it returns. The SDK helpers `w.video`, `w.audio`, `w.text_file` and the compare view helper are not in lane/workers either; the plugin keeps writing the declaration dicts itself and switches by itself when the helpers appear. `LEAXER_FFMPEG` needs no workers change (core forwards it through `extra_env`).
- **Manifest widgets and views**: `MD3/manifest-widgets-views.txt` is no longer empty: per node the widget declarations (`video`, `audio`, `text_file` with extensions, `select`, `color`) and the two `compare` views (image and video). It was produced from the manifest JSON; `check-manifest` itself prints only plugin, node count and hash (it belongs to another lane). The Rust spec resolving the same kinds is shown by `views_demo.txt`, and the engine runs below load these specs.
- **New engine runs for the nodes that had none** (three new example graphs in `python/plugins/leaxer-media/examples/`, all pass `check-graph`):
  - `video-compare` (CompareVideos, clip against a desaturated copy): two `video/mp4` records a and b, 640x360, 48 frames, AAC audio on a; `compare-video/frames-a-over-b.png` shows the colour frames over the grey frames, same content.
  - `audio-trim-save` (LoadAudio with start 0.25 and duration 1.0, SaveAudio flac, PreviewAudio): `audio/trimmed_00001.flac` is 1.000 s, 44100 Hz, mono (`ffprobe-media.txt`); `audio/waveform.png` shows the trimmed waveform. The preview record is `audio/flac` as well.
  - `latent-preview` (Sampler, PreviewLatent beside VAEDecode, SDXL, 12 steps): `latent/preview_t7-1.png` is the cheap latent decode (the same lighthouse composition, soft and blocky), `preview_t8-1.png` is the real decode.
  - Re-runs with the new binary: `video` (scaled mp4 with source audio, 320x180, 48 frames), `compare` (two seeds), `text` (three prompts, three images), `detect` (mask overlay); `sheet-text-detect-compare.png` shows the text images, the detector overlay and the two compare images.
- **Windows**: still read-only review; no Windows machine or Wine is available here, so the `file:\\?\` long-path form stays untested (fallback described in the table above). Nothing new was run.
- **Commit authorship**: author lines use the noreply address, as expected; the commit guard passed on every commit of this pass (no separate diff grep was run by me).
- **Open**: (1) lane workers: forward `FileValue.mime/meta` in `values.py` (both directions), derive `ValueMeta`, add the SDK widget and view helpers; then re-run `video`, `compare-video` and `audio` to see width, height and duration in the records. (2) The core-lane warning `manifest_hash does not match its nodes` appears four times at startup for some plugin(s) in this checkout; `python -m leaxer check` is ok for the core pack, the media and detect packs cannot be checked alone (they import `leaxer_core` from the shared environment), so the culprit was not identified.
