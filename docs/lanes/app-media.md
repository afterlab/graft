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
