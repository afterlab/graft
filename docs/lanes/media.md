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

