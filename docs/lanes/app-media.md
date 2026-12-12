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
