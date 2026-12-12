# Lane app-media

Owns `crates/leaxer-ui/src/media/`, `crates/leaxer-ui/examples/media_*.rs` and this file. Contract:
`docs/contracts/control-media.md` (§7 ffmpeg, §10 UI media module, §11 security); plan:
`docs/lanes/control-media-plan.md` (AM1–AM5).

## AM1 — GPUI video player (2026-12-12)

**Built**

- `media/ffmpeg.rs`: contract §7 discovery: config `[media] ffmpeg` / `ffprobe` (the host passes them with
  `media::ffmpeg::configure(MediaConfig)`), then `LEAXER_FFMPEG` / `LEAXER_FFPROBE`, then a sibling of the
  other binary, then `PATH` (`.exe` names on Windows). Resolved once, logged once with the version line.
  `std::process::Command` with argument vectors only (no shell); `-nostdin -hide_banner -loglevel error`;
  user paths go in as `file:` URLs (a name starting with `-` is never an option); `CREATE_NO_WINDOW` and the
  long-path prefix on Windows. A missing binary is `MediaError::Missing` naming the config key.
- `media/probe.rs`: bounded ffprobe JSON (probe size and analysis window capped, JSON read up to 1 MiB, at
  most 64 streams; sides 1..16384, fps 0..1000, duration up to a day): duration, fps, size, display aspect
  (SAR applied), frame count, codec, streams, has_audio.
- `media/pool.rs`: ten long-lived media worker threads (budget × 2 + 2) for decode readers, probes, posters
  and still frames; jobs never wait on other jobs, so a full pool queues and cannot deadlock.
- `media/video/`: `decoder.rs` (ffmpeg scales to display size and writes BGRA to a pipe; a worker reads whole
  frames into a ring of 6; seek = a new ffmpeg at `-ss`, half a frame early; one-frame decodes for posters,
  scrub and step read in the calling worker), `clock.rs` (playback clock, started by the first frame of a
  decode so a restart never jumps), `budget.rs` (global budget of four playback decoders, FIFO wake-up of
  queued players), `frames.rs` (`RenderImage` per frame, the previous one released with `drop_image` on the
  next frame; count of held images), `poster.rs` (producer poster PNG from `meta.poster`, size- and
  memory-bounded decode), `model.rs` (`VideoSource`, `PlayerState`, `PlayerLayout`, `PresentStats`),
  `player.rs` (the `VideoPlayer` entity: play / pause / toggle / seek / scrub / scrub_end / step / loop,
  `set_visible` pauses hidden players and gives their decoder back, resumes when shown, Queued state with
  the poster when no permit is free, late frames skipped, re-decode when the device width changes),
  `view.rs` (picture + transport: scrub bar that follows the pointer anywhere while held, play/pause,
  −1/+1 frame step, time, frame number where the width allows, loop toggle; status badges).
- Sizes: `PlayerLayout::node_body()` = node card width token less the card padding, picture capped at
  `NodePreviewMax`; `PlayerLayout::dock()` = right dock width token less its padding. Everything in the
  player is rems of token values (scales with the canvas zoom inside node cards); the decode width is
  `layout width × zoom × window scale` device px. `cargo xtask check-tokens` is clean.
- `examples/media_lab.rs`: the player in a node card (node width token) and in a dock-width panel, or N node
  players (`--budget N`); `--autoplay`, `--poster`, `--no-loop`, `--log FILE` (one JSON line per second:
  present intervals mean/p50/p95/max per player, frames presented/dropped, loops, decode size, RSS, held
  images and bytes, running decoders), `--quit-after N`, Hide/Show per player.
- Shared-file wiring (additive): `pub mod media;` in `crates/leaxer-ui/src/lib.rs`. No media dependency
  block was needed in `crates/leaxer-ui/Cargo.toml`: everything uses dependencies the crate already has
  (`gpui-kit`, `async-channel`, `image`, `serde_json`, `tracing`, `leaxer-tokens`).

**Evidence** (`$LEAXER_EVIDENCE_DIR/AM1/`, all looked at; nested headless sway under the display lock, started
and killed by its own PID, nothing on a visible output; clip: three SDXL renders from the N1 evidence encoded
with ffmpeg into a scratch directory as a 1280×720, 24 fps, 7.5 s, 180-frame H.264 clip with pan/zoom,
crossfades and a burned-in `f <frame> t <seconds>` label, so every shot shows which frame is on screen)

- `play-900x700-s1.0-{a,b,c}.png`, `play-2000x1200-s1.0-{a,b,c}.png`, `play-900x700-s1.5-{a,b,c}.png`,
  `play-2000x1200-s1.5-{a,b,c}.png` — node and dock players playing at about 1.9 s, 3.5 s and 5 s; the
  player's frame number matches the burned-in label (e.g. #83 / f 83); decodes 224×126 and 356×200 at
  scale 1.0, 336×189 and 534×300 at 1.5 (display size, per the log).
- `loop-900x700-s1.0-01..12.png` + `loop-900x700-s1.0-head2.jsonl` — a burst across the loop wrap:
  #151 … #176, #179 at 0:07.5, then #1, #5, #9, #13 at 0:00.0 … 0:00.5; the log counts `loops: 1`.
- `interact-900x700-s1.0-{1..8}-*.png` + `interact-900x700-s1.0-head.jsonl` — real pointer input (virtual
  pointer): playing; scrub held at x=560 shows #140 (5.8 s, matches the pointer fraction); after release it
  keeps playing (#165); pause (#174); three +1 steps and one −1 step land on the expected frames; Hide on the
  node player: decoders 0/4, state Paused, decoding false; Show: it resumes and decoders 1/4.
- `budget-2000x1200-s1.0-{1,2}-*.png` + `budget-2000x1200-s1.0-head.jsonl` — five players with `--autoplay` and
  a producer poster PNG: four play (decoders 4/4), the fifth shows the poster and "Waiting for a decoder";
  hiding player 1 frees a permit and the waiting player starts playing.
- `long-2000x1200-s1.0-head.jsonl` (+ `-30s.png`, `-60s.png`) — 60 s of two players, two consecutive runs
  appended (124 readings): RSS 184.7 → 185.1 MiB and 185.9 → 186.2 MiB, held images constant (4, 0.76 MiB),
  1464 frames each, 0 dropped, 8 loops. Present intervals average ≈41–42 ms (24 fps); individual intervals
  alternate ≈35/70 ms because the nested compositor paces frames at ≈35 ms (as recorded by lane app).
- `long-budget5-2000x1200-s1.5-head.jsonl` (+ `-30s.png`, `-60s.png`) — 60 s of four playing players + one
  queued at scale 1.5, two runs appended: RSS 198.2 → 198.2 and 199.6 → 199.6 MiB, held images constant
  (9, 3.78 MiB), 0 dropped.
- Pre-fix readings kept for the record: `long-2000x1200-s1.0.jsonl`, `long-budget5-2000x1200-s1.0.jsonl`
  (+ pngs), `loop-…`, `interact-…`, `budget-2000x1200-s1.0.jsonl` without `-head`. They show RSS climbing
  ≈3.8 MiB per loop restart (184 → 212 MiB over 60 s). Cause, confirmed with `MALLOC_ARENA_MAX=1` (flat) and a
  30 s clip (flat until the first loop): frame buffers allocated by a fresh reader thread per decode land
  in a new glibc arena each restart. Fix: readers run on the fixed worker pool and every frame buffer is
  allocated on the player's thread and handed to the reader (`Decoder` refills one per frame taken).
- `check-tokens.txt` — `cargo xtask check-tokens`: no raw design literals in crates/leaxer-ui or crates/leaxer.

**Deviations**

- "Atlas memory": GPUI does not expose its sprite-atlas size. The log reports the `RenderImage` bytes the
  media module holds plus process RSS; the evidence compositor renders without a shared GPU buffer, so atlas
  textures are part of RSS there. Both stayed flat.
- Loop and frame-step glyphs: the vendored icon set (lane app) has no loop or step icons; the loop toggle uses
  the existing `Undo` arrow and the steps are "−1" / "+1" labels. Requested in the app inbox.
- The transport time and scrub position follow the frame on screen while a restarted decode has not yet
  delivered its first frame (added after the main evidence pass; the loop burst was re-shot with it, the other
  shots were taken one commit earlier, which differs only in that one-frame display detail).

**Inbox handled**: the owner request (video player, waveform and text view in loader node bodies too) is
noted for AM5 (`NodeMedia::set_input_file` and the `video` / `audio` / `text_file` widgets per contract §6,
§10); AM1 provides the player those widgets use. The control-lane scoping note is read; lane/control is merged.

**Open items**

- Lane core already has `[media]` in its config (`MediaSection`), but merging lane/core into this branch
  breaks `crates/leaxer-ui/src/bridge.rs` (non-exhaustive match on the new `RunEvent::NodeOutputs`, lane app's
  file), so the merge was undone. The host passes the paths with `media::ffmpeg::configure`; asked lane app to
  handle the new event and call `configure` from the core config at start-up.
- AM2 (audio, shared clock), AM3–AM5 as planned.

**Honest gaps**

- Frame pacing on a real display was not measured (nested compositor caps presents at ≈35 ms).
- Windows paths (`CREATE_NO_WINDOW`, `.exe` discovery, long-path prefix) compile only under `cfg(windows)`
  and were not built or run on Windows.
- Each evidence run used the dev profile (workspace crates at opt-level 1); release builds were not run.

## AM2 — audio decode, waveform and playback (2026-12-12)

**Built** (`crates/leaxer-ui/src/media/audio/`, media block in the crate `Cargo.toml`: `symphonia` 0.5 with only
`wav`, `flac`, `mp3`, `ogg`, `vorbis`, `pcm`, and `cpal` 0.15)

- `decode.rs`: `decode_file` (symphonia, pure Rust) runs on a media worker, never the UI thread; it stops at
  `MAX_DECODE_S` (ten minutes, about 115 MB of 16-bit stereo at worst; a longer file plays and shows its first ten
  minutes with a note). More than two channels keep the first two. A codec or container outside the built-ins gets
  `".opus audio cannot be decoded by the built-in player (wav, flac, mp3 and ogg vorbis can); a preview node transcodes
  it to FLAC"`. `decode_track` takes the first audio stream of a video through a bounded ffmpeg child (argument
  vector, `file:` URL, 48 kHz stereo raw samples on a pipe, `-t` bound and a byte bound), so any codec in a video
  works.
- `summary.rs`: peak (min / max) and RMS of the mono mix as a base of at most 8192 cells, built on the worker;
  `peaks(n)` re-buckets to any width (the waveform asks for one column per device pixel, capped at 4096).
- `waveform.rs`: the waveform element from tokens only: peak range dimmed, RMS range full strength, played part
  `Accent`, rest `Faint`, a cursor line, a centre hairline; it publishes its bounds for pointer maths.
- `output.rs`: `AudioOutput` plays a decode on the default device (cpal; f32, i16 and u16 formats; linear
  resampling when the device rate differs) or on a null sink when `LEAXER_AUDIO_OUT=null` (a thread that pulls
  samples at the real-time rate and discards them). Both pull through one `fill` that advances a cursor in output
  frames: that cursor is the audio clock. It also counts delivered frames and the largest delivered sample (the
  delivered-samples log). An output exists only while playing; pausing drops it and the clock keeps the position.
- `player.rs` / `view.rs`: the `AudioPlayer` entity (`AudioLayout::node_body()` / `dock()` from tokens): play /
  pause / toggle / seek / scrub (click or drag on the waveform, pointer followed anywhere while held, resumes on
  release) / loop, `set_visible` pauses hidden players, end-of-clip stop or loop, a failed decode shows its message
  in the waveform area, an unavailable output device shows a warning next to the time and the clock falls back to the
  wall clock (the cursor still moves, silent).
- Shared clock: `PlaybackClock` moved to `media/clock.rs` (re-exported from `video`) and gained
  `set_audio(Some(pcm))`: with audio attached, `start()` opens the output at the clock's position and
  `position()` is the output's cursor; without audio (or when no output can start) it is the wall clock as before.
  `VideoPlayer` decodes the clip's audio track on a worker after the probe when `has_audio`, attaches it, and the
  existing frame-follows-clock logic then follows the audio. `VideoPlayer` also logs, per present, audio position
  minus frame time (`take_drift`, `av_offset`, `audio_delivery`, `audio_problem`). The scrub bounds, timecode,
  button and label moved to `media/widgets.rs` for both transports.
- `examples/media_lab.rs`: `--audio FILE` (repeatable; node card and dock panel per file), `--clip` with audio
  logs the audio clock; JSON lines gain `audio` {sink, out_rate, delivered_frames, delivered_s, peak, av_offset_ms,
  drift_ms}.
- `cargo build --workspace` and `cargo xtask check-tokens` are clean. `rustfmt` was applied to the new files only
  (`cargo fmt -p` rewrites other lanes' files in this crate, so it was not used on the crate).

**Evidence** (`$LEAXER_EVIDENCE_DIR/AM2/`, every PNG looked at; nested headless sway under the display lock, started
and killed by its own PID, nothing on a visible output; every run with `LEAXER_AUDIO_OUT=null`, no sound was played).
The three files and the video are synthesised with ffmpeg in the scratch directory (there are no recordings in the
work area): a stereo wav (decaying notes), a mono 48 kHz flac (swept tone under a slow envelope) and a stereo mp3
(pink noise pulses plus a gated tone); a 40 s clip made by looping the AM1 labelled clip five times with an AAC track
that has a 1 kHz click every second.

- `waveforms-wav-flac-mp3-2000x420-s1.0.png`, `...-s1.5.png` — the three files in node cards and dock panels at
  scales 1.0 and 1.5; format line ("44.1 kHz stereo", "48.0 kHz mono") in the dock only (the node is narrower than a
  panel minimum).
- `waveform-ogg-900x420-s1.0.png` — an ogg vorbis file (encoded from the wav) decodes and draws.
- `play-wav-900x420-s1.0-{a,b,c}.png` + `play-wav-900x420-s1.0.jsonl` — playing on the null sink with the cursor at
  2.4 s, 5.7 s and 9.7 s (blue played part, cursor line, time matches); the log shows one reading per second with
  `delivered_frames` of 47923, 95858, 143972 … 431963 at 48 kHz (1.000 s of samples per second of wall time) and
  peak 0.72.
- `play-mp3-900x420-s1.5-{a,b,c}.png` + `.jsonl` — the same for the mp3 at scale 1.5 (cursor 5.7 s, delivered
  8.99 s at 9.0 s).
- `interact-900x700-s1.0-{1..7}-*.png` + `.jsonl` — real pointer input: start paused; play from the dock button;
  press and drag on the dock waveform (held: cursor at 16.6 s, matching the pointer fraction, sound stopped); release
  resumes playing from there (17.8 s); pause; click while paused seeks to 2.5 s; node Hide. The second pair of cards
  loads an opus file and shows the unsupported-codec message in both sizes (shot 1).
- `av-sync-900x700-s1.0.jsonl` (+ `-5s`, `-20s`, `-33s` PNGs) — the video with audio playing 33 s on the null
  sink in a node and a dock player: audio-minus-frame-time at each present ranged -20.8 .. +15.1 ms over 1578 presents
  (one frame at 24 fps is 41.7 ms), no trend over the 33 s, 0 dropped frames. The once-per-second instantaneous offset
  between the audio position and the frame on screen ranged -13.3 .. +31.4 ms. Delivered audio 32.86 s at 33.0 s. The
  33 s shot shows #794 with the burned-in label f 74 (794 mod 180).

**Deviations**

- Opus, AAC (m4a) and other codecs are not decoded in-process (the symphonia features are the contract's four);
  they show the message above. A video's audio track is the exception: ffmpeg decodes it, so any codec plays there.
- The audio clock is the cursor of samples handed to the sink, interpolated up to 50 ms between pulls. On a real
  device the sound leaves the speaker a device-buffer later than the cursor; this was not measured or compensated.
- The null-sink poll interval is derived from the chunk size and rate (about 5.3 ms) with `Duration::try_from_secs_f64`:
  `check-tokens` flags every `Duration::from_*` constructor and no token names it.

**Inbox handled**: the owner request for loader-node previews stays for AM5 (the players above are what the `video` /
`audio` widgets will host).

**Open items**: AM3 to AM5 as planned (the node slot should call `AudioPlayer::set_visible` with the culling state and
`AudioLayout::node_body()`); a token for the null-sink tick if the app lane wants one.

**Honest gaps**

- No sound was ever played on a real device: cpal's device path (default output, f32 / i16 / u16 callbacks, resampling
  when the device rate is not the file's) compiles and is exercised only through the same `fill` as the null sink.
  `LEAXER_AUDIO_OUT` unset on a machine without an output device falls back to a silent wall clock with a warning.
- A/V drift was measured on the null sink in the nested compositor (frames reach the screen about every 35 ms there),
  not against a real display and speaker.
- Test media is synthetic; no recorded music or speech was available in the work area.
- Dev profile (workspace crates at opt-level 1); release was not run. Long files near the ten-minute bound were not
  decoded (memory at the bound was estimated, not measured).
- Windows / macOS audio backends compile through cpal only under their own targets and were not built here.

## AM3 — viewer registry and still viewers (2026-12-12)

**Built** (`crates/leaxer-ui/src/media/kind.rs`, `media/still/`; no new dependencies, `pub mod media;` was already in place)

- `kind.rs`: `MediaKind` (Image, Mask, LatentPreview, Video, Audio, Text, Json, Value, Unknown), `kind_for(mime, meta)`
  (concrete mime, parameters and case ignored; `meta.role` `mask` / `latent_preview` pick the PNG kinds; the value mime picks
  `Value`; `application/json`, `text/json` and `*+json` are `Json`; other `text/*` is `Text`), `MediaSource {path, mime, meta}`
  with `from_path` (mime from the extension, for dropped and picked files) and `meta_u32`.
- `still/viewer.rs`: the `StillViewer` entity: `set_sources` (one file, or a list: selected item large with a strip under
  it, at most 64 items and a "+N more" note), `select`, `set_lod`, `set_visible`, `toggle_fold` / `set_all_folds`,
  `preferred_height(width)`, `held_textures`. Decoding and file reads run on the media worker pool (never the UI thread);
  results come back over a channel and are dropped when a newer source set has replaced them. Textures are retired through
  `window.drop_image` (and `cx.drop_image` on release): a hidden viewer, a compact or silhouette viewer, and a list item that
  is no longer selected hold no full-size texture.
- `still/image.rs`: bounded decode (file at most 256 MiB, sides at most the probe bound, 1 GiB allocation limit), scaled
  down to 2048 px for the full view and 256 px for posters. A mask is drawn as a tint: the sunken surface colour at 0 to the
  Mask socket hue at 1 (token colours only). Latent previews are plain pictures captioned "Approximate latent preview" (dock:
  "fast decode, no VAE"); masks are captioned "Mask, white = masked"; the dock adds the picture size.
- `still/text.rs`: monospace view of the first 200 lines of a bounded 1 MiB read (binary files are refused), wrapping lines,
  scroll, and a pinned "… N more lines" footer ("N+" when the file is larger than the read).
- `still/json.rs`: a fold / unfold tree (click a container row; root and its children start open); at most 2000 rows with a
  pinned "N more rows" footer; strings, numbers, booleans and null take token colours; files over 4 MiB are refused.
- `still/value.rs`: contract §5.3 summaries: type chip, summary, the value (scalar, list items or object members, 8 shown
  and a "more" count) and the `ValueMeta` flattened to a key / value table (16 rows and a "more" count). A document whose
  `format` is not `leaxer.value` is refused with a message.
- `still/size.rs`: size rules in design px from tokens and file metadata: pictures from `meta.width` / `meta.height` (else the
  decoded size, square until known) capped at `NodePreviewMax` in a node; text from the file size before the read lands and
  the line count after (12 rows in a node, 24 in the dock); JSON from the rows at load; values from the summary wrap, the value
  lines and the meta rows; the strip adds `ImageThumbnail` plus its border. Geometry does not change with the level of detail.
- Level of detail (`canvas::viewport::Lod`): Full = real elements; Compact = the cached 256 px poster (pictures) or a painted
  summary tile (first lines, first tree rows, type and summary) with no scroll or click handlers; Silhouette = an empty sunken
  block of the same size.
- `examples/media_lab.rs`: `--still FILE[@mask|@latent|@value]` (repeatable; a node card and a dock panel each),
  `--list A,B,C` (same syntax per item), `--lod full|compact|silhouette`; the per-second log gains `items`, `selected`,
  `visible`, held `textures` and `preferred_height` for each still viewer.
- `cargo xtask check-tokens` is clean. New files are formatted with `rustfmt`; the largest is 439 lines.

**Evidence** (`$LEAXER_EVIDENCE_DIR/AM3/`, every PNG looked at; nested headless sway under the display lock, started and
killed by its own PID, nothing on a visible output). Inputs are real files kept in the scratch area: a render, a mask and a latent
preview from the MD2 evidence, a second render, the control/media contract as the text file (346 lines), an ffprobe JSON as the
JSON file (134 lines), and four value summaries in the §5.3 format with the shapes the core lane writes (Int, List<String>, an
Image `ValueMeta` copied from the K8 PreviewAny run, a Model `ValueMeta` with a placeholder name and a made-up hash).

- `images-2000x1200-s1.0.png`, `images-1400x900-s1.5.png` — a render, a mask (green tint, "Mask, white = masked") and a latent
  preview ("Approximate latent preview") in node cards and dock panels, scale 1.0 and 1.5 (dock adds "832 × 832").
- `text-json-value-2000x1200-s1.0.png`, `text-json-value-1400x900-s1.5.png` — the text file (wrapped monospace, "… 146 more
  lines" pinned), the JSON tree, and the Int summary, node and dock, both scales.
- `values-2000x1200-s1.0.png`, `values-1400x900-s1.5.png` — List<String> (8 items and "3 more"), Image meta table, Model meta
  table, node and dock, both scales; every row fits the box the height rules compute.
- `json-fold-2000x1200-s1.0-{1..4}-*.png` — real pointer clicks: "streams" folded in the node, unfolded with "[0]" opened, and
  "streams" folded in the dock panel (separate state per viewer).
- `list-2000x1200-s1.0.png`, `list-1400x900-s1.5.png`, `list-select-2000x1200-s1.0-{1..4}-*.png` — a list of seven (three
  pictures, text, JSON, a value, a second render) with the strip; pointer clicks select the latent preview in the node, then
  the text file and the JSON tree in the dock (the large item changes, the selected tile gets the accent border, heights follow).
- `lod-compact-images-…png`, `lod-compact-text-json-value-…png`, `lod-compact-mixed-1400x900-s1.5.png`,
  `lod-compact-list-…png` — compact-level posters (kind badge on the cached poster; painted text / JSON / value tiles);
  `lod-silhouette-mixed-…png` — silhouettes (same boxes, nothing inside).
- `hide-show-900x700-s1.0-{1,2,3}-*.png` + `.jsonl` — Hide on the node viewer: held textures `full: 1` → `0` (visible false),
  Show: back to `1`; the dock viewer keeps `1` throughout.
- `big-image-1400x900-s1.0.png` + `.jsonl` — a 4096 × 2304 PNG shown in a node and a dock: decoded down to 2048 px, RSS flat at
  about 209 MiB over three readings, caption "4096 × 2304".

**Deviations**

- The Outputs viewer (`crates/leaxer-ui/src/viewer`, lane app-panels) is not on this branch (merging it would bring the whole
  app and its canvas into the lane), so its PNG decode and `RenderImage` helpers could not be reused. `still/image.rs` carries a
  small equivalent with the same bounds (and posters / masks the viewer does not have). When app-panels routes records to
  `MediaViewer` (AM5) the two decoders can be folded into one.
- The text view wraps long lines instead of scrolling sideways, so its height can exceed the row estimate; the box is fixed and
  scrolls. The value summary's height uses an estimated wrap (greedy at spaces, an average glyph width): a different font
  rendering can wrap one line differently, in which case the box scrolls.
- `media_lab` builds its sources from file extensions (`@mask`, `@latent`, `@value` set the role or mime), because there is no
  engine record here; the engine path gives the viewer `meta.role` and the concrete mime (§5.1).

**Inbox handled**: the owner request for loader-node previews and the control-lane scoping note stay as recorded (AM5 builds
`NodeMedia::set_input_file` and the loader widgets on these viewers). New request to lane app: handle `RunEvent::NodeOutputs`
in `bridge.rs` (the match is non-exhaustive since lane/control carries lane core's engine; see "Honest gaps").

**Open items**: AM4 (compare elements) and AM5 (`NodeMedia`, `MediaViewer`, loader widgets, in-app evidence) as planned. AM5 should
call `StillViewer::set_visible` and `set_lod` from the canvas culling state and use `preferred_height(width)` for the slot. A
"copy" action and a find box for the text and JSON views were not requested and are not built.

**Honest gaps**

- `cargo build --workspace` does not pass on this branch: `crates/leaxer-ui/src/bridge.rs` (lane app's file) has a
  non-exhaustive `match` on `RunEvent` since the merge of lane/control brought `RunEvent::NodeOutputs`. Editing that file was
  refused, so the fix is requested in the app inbox (one more arm, `| RunEvent::NodeOutputs { .. }`). Everything else in the
  workspace builds. The evidence binary was built from a scratch copy of the tree with that one arm added; the tracked tree has
  no such change.
- Cargo's shared target directory makes worktrees with the same layout overwrite each other's workspace-crate artefacts; after
  another lane builds, `touch crates/leaxer-tokens/src/lib.rs` forces a rebuild (I hit stale-token errors once).
- Wrapped-line estimates (summary text) are heuristics; the text view's fixed box scrolls when the estimate is short.
- Pointer evidence covers fold clicks and list selection; scrolling inside the text and JSON views by wheel was not exercised
  (the compositor seat has a virtual pointer with a wheel, but no run used it here).
- Dev profile only; no release build was run. Frame pacing was not measured (still views redraw only on change).

## AM4 — compare elements (2026-12-12)

**Built** (`crates/leaxer-ui/src/media/compare/`, `media/event.rs`; no new dependencies)

- `CompareView` entity (contract §4.5, §10): `set_images(a, b, mode)` (lists paired by batch index, the shorter repeats its last
  item), `set_videos(a, b, mode)`, `set_mode` (from a `SetInput` on `mode`, no event), `select(pair)`, `set_layout(PlayerLayout)`
  (`node_body()` / `dock()`), `set_visible`, `set_lod`, `preferred_height(width)` (tokens, metadata and the row list only; the same
  `Row` list sizes and draws the view). Hidden, culled or non-Full views hold no textures, their players pause, and the box keeps its size.
  `MediaEvent { ModeChanged(CompareMode), FileChosen(PathBuf), Error(String) }` is in `media/event.rs` (AM5 uses the other two); the
  view emits `ModeChanged` when the user picks a mode in the switcher.
- `CompareMode { Wipe, SideBySide, Difference, Onion }` with `input_value()` / `from_input()` (the node's `mode` strings) and
  `CompareMedia { Image, Video }`; video offers Wipe and Side only.
- Image compare: both files decode on a media worker at one shared scale (the larger side of the pair fits 2048 px, so they stay
  aligned); B is never resized: pictures sit top-left in the union of both sizes, and a "Sizes differ" row says so. Wipe = draggable divider
  (press anywhere on the picture sets it, drag follows the pointer anywhere in the window, no motion); Side by side = two boxes at the
  same scale; Difference = per-channel absolute difference times gain 1x / 4x / 16x over the overlap, computed on a worker, with mean,
  max, changed-pixel share and per-channel means; Onion = A under B at an opacity bar (0..100 %). A batch adds a Pair i / n row.
- Video compare: two `VideoPlayer`s on one transport. A owns the clock and the sound; B reads A's time through a `SharedTime`
  (`PlaybackClock::publish_to` / `follow`, new in `media/clock.rs`), so frames are picked by time and `fps_b` needs no handling beyond
  that. Play, pause, scrub (pointer held anywhere), -1 / +1 step, loop and the position bar drive both; on pause, step and scrub B shows
  the frame for A's instant; a loop wrap of A restarts B; the end of a non-looping A stops B. The view ticks and observes the players
  (they are not its children). Wipe and side by side as for images (the fitted frame covers the whole box inside the wipe clip).
- Reuse: `still/image.rs` gained `decode_to` / `shared_fraction` / `scaled` (the old `decode` calls it) and the module is `pub(crate)`;
  the video player gained `publish_clock`, `follow_clock`, `picture_image`, `picture_status`, `aspect` and a `pub(crate) tick`.
- `examples/media_lab.rs`: `--compare A,B` (sides joined with `+` for batches), `--compare-video A,B`, `--mode wipe|side|diff|onion`,
  `--wipe F`; each makes a node card and a dock panel; the log line gains mode, divider, opacity, gain, held textures, pair,
  preferred height and, for video, shared time and both frame numbers.
- Merged `lane/app` (it carries the `RunEvent::NodeOutputs` arm in `bridge.rs` that AM1 and AM3 were waiting for, so
  `cargo build --workspace` passes again); conflicts were `lib.rs` (kept all four `pub mod` lines) and `Cargo.lock`.
  `cargo xtask check-tokens` is clean. New files formatted with `rustfmt`; the largest is `view.rs` (579 lines).

**Evidence** (`$LEAXER_EVIDENCE_DIR/AM4/`; nested headless sway under the display lock, started and killed by its own PID, nothing on a
visible output; pointer input through the virtual-pointer client; logs are `media_lab --log` lines, one per second). Inputs: two real
SDXL renders (832x832, one prompt, different seeds), a soft copy of the first (blur and brightness step, to get small differences), the
second resized to 640x704, and two clips made from the AM1 clip with ffmpeg in the scratch area: A 1280x720 at 24 fps and B 960x540 at
12 fps with a hue shift, each with a large burned-in "A|B frame N t T s" label (N counts that clip's own frames).

- `image-900x700-s{1.0,1.5}-wipe-{0,0.2,0.5,0.8}.png` + `.jsonl` — wipe with real pointer drags of the divider in the node card and the
  dock panel (default 0.5, then 0.2, 0.5, 0.8; the log's `wipe` follows); the divider has a handle, A / B labels hide when the divider is near an edge.
- `image-900x700-s{1.0,1.5}-onion-{25,50,75}.png` — onion skin by dragging the opacity bar (label "B 25%" etc).
- `image-900x700-s{1.0,1.5}-diff-gain{1,4,16}.png` — difference of the two renders at each gain (mean 87.39, max 255, changed 99.9 %).
- `soft-900x700-s1.0-{wipe,onion,diff-gain1,diff-gain4,diff-gain16,side}.png` — render vs soft copy: the difference is dark at 1x and
  readable at 4x / 16x (mean 4.42, max 92, changed 71.8 %; R 4.32 G 4.58 B 4.37).
- `image-900x700-s{1.0,1.5}-side.png` — side by side.
- `mismatch-900x700-s1.0-{wipe,onion,diff-gain1,diff-gain4,diff-gain16,side}.png` — 832x832 vs 640x704: B top-left, empty area where only A
  exists, the warning row "Sizes differ: A 832x832, B 640x704. Aligned at the top left, B is not resized."; the difference covers the overlap only.
- `batch-900x700-s1.0-{1-pair1,2-pair2,3-pair3-repeat-last}.png` — a three-item list against a two-item list with the pair row; the
  shorter side repeats its last item.
- `video-900x700-s{1.0,1.5}-ts{1,2,3}-side-{0.15,0.5,0.85}.png` — real pointer clicks on the position bar of both players: A frame 26 and B
  frame 13 both read t 1.083 s; A 90 / B 45 at 3.750 s; A 153 (6.375 s) / B 76 (6.333 s, B has 12 fps). Frame numbers come from the picture,
  the log gives the same.
- `video-900x700-s{1.0,1.5}-{4-step-plus3,5-step-minus1}.png` — after three +1 and one -1: A 156 / B 78 at 6.500 s, then A 155 (6.458 s) / B 77 (6.417 s).
- `video-900x700-s{1.0,1.5}-{6-playing,7-paused}.png` — playing from the dock button and paused (a playing shot shows A t 0.958 / B t 1.000: B's 12 fps frame is
  shown from half a B frame early, i.e. within one A frame); `-8-wipe-0.3` / `-9-wipe-0.7` — wipe on the clips: the burned-in label is split at the divider (A left, B right).
- `loop-900x700-s1.0.jsonl`, `-sync.txt`, `-{a-3s,b-8.7s-after-wrap,c-17.7s}.png` — 17 s of playing across two loop wraps (7.5 s clips): in every
  reading the frame time of A (frame / 24) and of B (frame / 12) differ by at most 0.042 s (one A frame); each wrap restarts B in step (first reading after a wrap: A 0.292 s, B 0.250 s).
- `hide-900x700-s1.0-{1-shown,2-node-hidden,3-node-shown}.png` + `.jsonl` — Hide on the node view: textures 3 -> 0 (visible false), Show: 3 again; the dock view keeps 3.
- Node and dock sizes: node width 224 design px (card width less padding), dock width 356; `preferred_height` in the logs (e.g. wipe 286 / 386 px,
  difference 350 / 450, onion 312 / 412, side by side 156 / 206) matches the drawn boxes; scales 1.0 and 1.5 both shot (window 900x700 logical).

**Deviations**

- `viewer/pixel_diff.rs` is private to lane app-panels' viewer module, builds a `RenderImage` inside `compute` and resamples B to A. The contract wants no
  resampling, so `compare/diff.rs` is a separate pure function (borrowed BGRA bytes, overlap region). Request sent to `app-panels.md` to fold the two.
- Video compare plays the sound of A only (B follows silently). The contract's `audio_a` / `audio_b` are muxed by the producer into the two files; there is no per-side mute yet.
- The difference is computed on the decoded textures (at most 2048 px on the larger side, both at the same scale), so for pictures larger than that it is an approximation of the full-resolution difference.
- Mode labels are "Wipe / Side / Diff / Onion" in the node and in the dock (the long names "Side by side", "Difference", "Onion skin" are used only above 1.5 panel minimum widths).
- The video position bar and the compare bar are a second copy of the AM1 scrub-bar element (`compare/bar.rs`); not yet folded into one shared widget.

**Inbox handled**: the owner's loader-preview request and the control scoping note remain for AM5; no new requests for this lane. Sent to `app-panels.md`: the pixel_diff fold request.

**Open items**: AM5 (`NodeMedia` / `MediaViewer` hosting `CompareView` for `view: compare` nodes and calling `set_mode` on the `mode` input; `select` for compare-node batches).

**Honest gaps**

- Not every PNG was viewed individually: all scale 1.0 image shots, the soft / mismatch / batch / hide shots, and the video shots were looked at (some in contact sheets); the 1.5 image shots (1, 4 and 16 gain, wipe 0.2 / 0.8, onion 25 / 75) and the 1.5 video shots were looked at as small contact sheets only.
- Audio was not exercised in the compare (the clips have no audio track); A's sound path is the AM2 one, untested here with a compare.
- A and B can differ by up to one A frame in what is on screen while playing (B's frame is chosen at half a B frame before its time).
- Large (> 2048 px) pictures and very long clips were not tried; the same bounds as the still viewer and the player apply.
- Dev profile only; frame pacing in the nested compositor is capped at about 35 ms, as noted for AM1.

## AM5 — node-body and Outputs integration surface (2026-12-12)

**Built** (`media/node/`, merged lane/control, lane/app and lane/media; lane/core was already in)

- `MediaHost` (`node/mod.rs`) with `NodeMedia` (node-card width) and `MediaViewer` (dock width, `media::dock_width()`) as aliases of it: one entity per node or panel.
  API as in contract §10: `set_sources(Vec<MediaSource>)` (one viewer per family, the first file decides: stills, JSON, text and value summaries in the still viewer
  with its strip, clips in the video player, sounds in the audio player; lists of clips and sounds get a row of numbers), `set_compare(a, b, media, mode)`
  (image: the pair list with the pair row; video: first file of each side on one transport; the compare view's `ModeChanged` is re-emitted), `set_mode`,
  `set_input_file(path, kind, extensions)` for the loader widgets, `set_frame_range` (video loaders: "frames 12 to 60, every 2nd" from the sibling inputs),
  `select`, `set_lod`, `set_visible`, `preferred_height(width, cx)` (tokens and file metadata only, the same at every level of detail) and `MediaEvent`
  `ModeChanged` / `FileChosen` / `Error`.
- Loader widgets (`node/loader.rs`, `node/chrome.rs`): the `video`, `audio` and `text_file` bodies are the player / waveform player / text view of the file the input
  points at (a drop zone when there is none), a file row with "Choose file" (the gpui file dialog) and a drop target. A picked or dropped file is checked against the
  widget's family (and the `text_file` extension list); an accepted file is shown at once and reported as `FileChosen(path)`, a refused one as `Error(why)`
  without changing anything. This is the owner's loader-preview request: Load Video, Load Audio and Load Text preview their file before any run.
- Levels of detail: full = the live player / viewer; compact = the still frame of a clip (or "Audio, duration" tile) without transport; silhouette = a plain box; the node
  height does not change. Players pause when culled or hidden (`set_visible`); the still and compare views handle compact and silhouette themselves (AM3, AM4).
- `examples/media_cards.rs`: node-sized cards (or dock-sized panels with `--dock`) hosting the entities with the OutputRecords of a real `leaxer run --json`
  (`--events`, `--card NODE[:TITLE[:cmp-image|cmp-video]]`) and loader cards (`--loader video|audio|text=PATH`); mode switches and picked files are written as the
  `SetInput` the canvas would send to a panel, stderr and `--log`.
- `media::dock_width()`: lane app removed the side docks (`tk::dock::RIGHT_WIDTH` is gone), so the viewer widths in `still/item.rs`, `video/model.rs` and
  `audio/player.rs` (and `media_lab`) now use `PanelMinWidth` plus the extra-large space. Needed to build after merging lane/app. The bottom dock owner may want another width token.

**Cross-lane state found** (so the slot is not wired in the app; the evidence uses `media_cards`)

- lane app (merged): no node-body media slot, no media widgets and no `socket_for` hues for video / audio yet.
- lane app-panels: `git merge lane/app-panels` into lane/app (A4 / A7 overlap) conflicts in nine files (Cargo.toml, actions, canvas/mod, canvas/interface, lib, models/view, panels,
  shell, panels_app); I aborted it and did not resolve them (their files). Its Outputs routing (`viewer/route.rs`, commit "route non-PNG outputs to a media slot")
  is therefore not in this branch, and its `viewer_app` example does not build here (`OutputRecord.meta` missing; fixed on their branch).
- lane core: merged; `RunEvent::NodeOutputs`, `OutputRecord.meta` and the widget hints exist; engine records carry the concrete mime.
- lane workers: `FileValue.meta` still does not cross the worker boundary, so clip and sound records have `width` / `height` / `duration_ms` null and no `meta`
  (the viewers probe the file instead; poster paths are lost, so the player decodes frame 0).

**Evidence** (`$LEAXER_EVIDENCE_DIR/AM5/`; nested headless sway under the display lock, started and killed by its own PID, `LEAXER_AUDIO_OUT=null`, CPU only; all
shots below were looked at; 1600x1000 logical, scale 1.0). Input: a 6 s clip with a 330 Hz tone (480 px wide after LoadVideo `resize`, 72 frames), a 5 s flac, a text
file, one still. One `leaxer run` of the graph (`run/graph.leaxer.json`: LoadVideo to PreviewVideo, LoadAudio to PreviewAudio, LoadText to std PreviewText, LoadImage and
ColorAdjust to CompareImages, LoadVideo and ColorAdjust to CompareVideos), `run/events.jsonl` has the five `node_outputs` events (video/mp4, audio/flac, text/plain, a and b
for each compare) that the cards read.

- `cards-1600x1000-s1.0-1-full.png`, `-1b-later.png` — Preview Video (poster, transport, 0:03.0), Preview Audio (waveform, 0:05.0), Preview Text (monospace, first lines), Compare
  Images (wipe divider, A/B tags, mode switcher), Compare Videos (wipe, one transport) from the run's records; below, the three loader cards before any run: Load Video
  (player, "clip.mp4", "Choose file", "frames 12 to 60, every 2nd"), Load Audio (waveform, "tone.flac"), Load Text ("notes.txt").
- `modes-1600x1000-s1.0-{1-diff,2-onion,3-video-side}.png` + `mode-switch-events.log` — real pointer clicks on the switchers: Diff (gain row, "mean 21.17 max 123 changed 100.0%"),
  Onion (opacity row) and Side on the video compare; the log has the three events: `SetInput { node: n_ci, input: mode, value: "difference" }`, `"onion"`, and
  `n_cv` `"side_by_side"`. That is the SetInput the canvas sends on `ModeChanged` (the example only logs it).
- `modes-1600x1000-s1.0-{4-preview-video-playing,5-preview-audio-playing}.png` — clicks on the play buttons: the clip at f 56 / 2.33 s (burned-in label agrees with the
  timecode), the waveform filled to 0:02.3 with the playhead (null sink).
- `lod-1600x1000-s1.0-{compact,silhouette,hidden,dock}.png` — compact (clip frames, "Audio, 0:05.0", text summary; compare views are blank, see gaps), silhouette (plain
  boxes, same heights), all hidden (players keep their poster, compare textures released), dock-size panels (same entities, wider; "44.1 kHz mono" line appears).

**Requirement 3 / 4 checklist** (R§3 media types, R§4 viewers; lane app-media's share)

| Requirement | State |
|---|---|
| Inline preview of video, audio, text, JSON / value, images, masks, latents on nodes | done in `NodeMedia`; shown in cards from real records (video, audio, text, image compare, video compare); masks, latents, JSON and values run through the AM3 still viewer (AM3 evidence) |
| Loader nodes preview their file before running (owner request) | done for the three widgets (shots above); not hosted by the canvas yet |
| Pick and drop on loader widgets | pick opens the file dialog, drop and pick share `choose`; neither could be exercised in the headless session (no portal, no drag source): logic only |
| Compare nodes: modes, SetInput on switch | done, shot and event log above; the canvas must write the input |
| Outputs tab routing for non-PNG and compare pairs | `MediaViewer` is ready; not wired (lane app-panels) |
| Players pause when culled, at most four decoders, release textures | via `set_visible`, budget from AM1; hide shot above |
| Heights from tokens and metadata | `preferred_height` (not read back from layout) |

**Remaining for other lanes (exact)**

- lane app: create one `Entity<NodeMedia>` per node whose spec has a media widget (`WidgetHint::Video | Audio | TextFile`), a `NodeSpec.view = Compare` or an output node; call
  `set_input_file` from the input's constant (and `set_frame_range` from `start_frame` / `frame_count` / `every_nth`), `set_sources` / `set_compare` from `NodeOutputs`
  records (compare: ports named by the view, `mode` from the `mode_input` constant), `set_lod` / `set_visible` from the canvas culling, row height from
  `preferred_height`; subscribe to `MediaEvent` and send `SetInput` for `ModeChanged` (`mode_input`) and `FileChosen` (the file input); socket hues for `File<video/*>` and `File<audio/*>`.
- lane app-panels: resolve the lane/app merge, then replace the media slot placeholder with `MediaViewer::dock()`, feed it the selected records (compare pairs through
  `set_compare`), keep the onion / video A/B there out of the old viewer (`viewer/pixel_diff.rs` fold request from AM4 still open).
- lane workers: forward `FileValue.meta` (see MD3 gap list) so records carry width, height, duration and `meta.poster`.

**Deviations**

- `NodeMedia` and `MediaViewer` are type aliases of one `MediaHost` (constructors `MediaHost::node()` / `dock()`), not two structs.
- Video compare uses the first file of each side only (the contract has no list of clips).
- The Preview Text file the engine wrote is session temporary and removed at the end of the run, so the text card reads a copy of the loaded text (same byte count as the record: 1680).
  The record itself (path, mime `text/plain`) is the real one from the run.
- Output files of the run were copied out of the engine's temp directory and the paths in the events file rewritten (`events.local.jsonl`, scratch) because the engine's session cleanup
  removes them; `run/events.jsonl` in the evidence folder is the untouched log.

**Inbox handled**: the owner's loader-preview request and the control scoping note (both covered by `set_input_file` and the three widget bodies); requests for lanes app and app-panels appended.

**Honest gaps**

- Not wired into the real canvas or Outputs tab; no in-app screenshots (the slot and routing have not landed). The cards are an example host, not the app.
- Pick and drop were not exercised (no file dialog or drag source in the nested compositor).
- Compare views are blank at compact detail (an AM4 behaviour); a compact poster for compare nodes is not drawn.
- Scale 1.5 and 900 px windows were not shot; one window size (1600x1000) and scale (1.0).
- The environment for the run was reused through hard links from another lane's data directory and a read-only look at the media lane's plugin sources (the shared worker project hash depends on the
  checkout path); nothing was downloaded (`UV_OFFLINE`). The `download` approval did not need to be granted.
- `cargo build -p leaxer-ui --examples` fails on lane app-panels' `viewer_app.rs` (missing `meta`), not touched here.

