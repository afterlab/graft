# Control and media group — plan

Binding inputs: [REQUIREMENTS.md](../REQUIREMENTS.md), [PLAN.md](../PLAN.md) §3 workflow rules and the
contract [control-media.md](../contracts/control-media.md). Requirements of this group (2026-12-12), all in
one release, one validation and one landing:

1. ControlNet for SDXL and FLUX.1: preprocessors (none / pre-made map, canny, depth, lineart, openpose via
   DWPose, soft edge / HED, tile), apply with strength and start/end percent, several stacked controls,
   union-model control-type selection, works in the hires and detailer paths, low-VRAM friendly.
2. IP-Adapter for SDXL (ViT-H base, plus, plus-face) and FLUX.1 (XLabs v2 layout with CLIP ViT-L): image
   encoder loading, weight, weight type, start/end, several reference images, attention mask.
3. Preview nodes for every media kind: images (exists), video, audio, text, any value, masks, latents (fast
   approximate decode), shown inline on the node and in the bottom-dock Outputs tab.
4. Compare nodes for images (wipe, side by side, difference, onion skin) and videos (synchronised A/B
   playback with wipe and side by side).
5. Media basics: load video (frames as an image batch, fps, audio track), images to video / save video
   (ffmpeg, mp4/webm, fps, quality), load audio, save audio; Windows-aware (ffmpeg discovery or configured
   path, no shell strings). Loader nodes also show inline previews; Load Text belongs to the same set.

## 1. Lanes and ownership

| Lane | Owns | GPU |
|---|---|---|
| control | `python/plugins/leaxer-control`, `docs/contracts/control-media.md`, this plan, `docs/lanes/control.md` | yes |
| media | `python/plugins/leaxer-media`, `docs/lanes/media.md` | yes (latent previews and gates only; ffmpeg is CPU) |
| app-media | `crates/leaxer-ui/src/media/`, new `crates/leaxer-ui/examples/media_*.rs`, `docs/lanes/app-media.md`; additive one-line wiring in `crates/leaxer-ui/src/lib.rs` (`pub mod media;`) and a media dependency block in `crates/leaxer-ui/Cargo.toml` (the arrangement A6 used, recorded in the lane notes) | no (`CUDA_VISIBLE_DEVICES=`) |

Seams in other lanes (contract §9) were sent to those lanes' inboxes with this plan. Every package below
that needs one says so and runs the part that does not need it first.

## 2. Packages

◆ = the lane's risk-retiring package; its evidence is reviewed before the next package starts.
Sizes are changed lines. Evidence goes to `$LEAXER_EVIDENCE_DIR/<id>/` with a one-line note per
artefact in the lane notes; every image, screenshot and transcript is looked at.

### Lane control

| ID | Package | Needs | Evidence | Size | Model |
|---|---|---|---|---|---|
| CT1 ◆ | SDXL ControlNet end to end (standalone gate on the core pieces, no hook needed): plugin skeleton (`pyproject`, lock, manifest), ControlNet loader (diffusers single-type and union layouts, LDM layout through the diffusers converter, fp16, sibling `config.json` read as JSON, vendored fallback configs), hint preparation (crop/fit/stretch to latent×8), canny preprocessor, residual computation per conditioning entry, sigma window from start/end percent, stacking, union control type | extra model download complete | real SDXL checkpoint + real photo → canny map → renders: no control vs control at strength 0 / 0.5 / 1, start/end 0–0.5 vs 0.5–1, canny + tile stacked, union model with `canny` vs `depth`-typed hint; residual differential vs the reference implementation imported in-process from a scratch script (max abs diff printed); VRAM and step time printed | 1,300 | Opus |
| CT2 | Preprocessors: DepthMap (Depth Anything V2), Lineart (realistic + coarse), OpenPose (DWPose ONNX, body/hands/face, keypoint JSON), SoftEdge (HED, safe), TileResample, Canny polish; `resolution` and `device`; weights-only loading; small vendored Apache/MIT model definitions with licences | CT1 | contact sheet per preprocessor on three real images (photo, portrait, anime-style render) with timings CPU vs GPU; a pickle that needs code execution refused (log) | 1,300 | Sonnet |
| CT3 | ControlNet in the real sampler: register the control extension on the nodes-lane hook, ApplyControlNet node, conditioning `control` extras (§5.4), `region` cropping, hires pass, TiledUpscale with a tile ControlNet, FaceDetailer with control, memory modes (`model_offload`, sequential) with controls resident | CT1, nodes hook + Sampler `region`, nodes-image region wiring | node-harness and `run_node` renders through Sampler: one control, two stacked, hires 1.5×, 2× tiled upscale with tile control, face detail with control vs without; peak VRAM per memory mode; manifest regenerated + `cargo xtask check-manifest` | 1,200 | Opus |
| CT4 | FLUX.1 ControlNet: XLabs layout (own module on diffusers blocks, hint through `input_hint_block`), diffusers `FluxControlNetModel` layout incl. union without mode embedder (VAE-encoded packed hint), expanded block residuals into the FLUX adapter, fp8 cast-on-call option, offload with fp8 and GGUF bases | CT3 | FLUX dev renders: canny and depth (XLabs), union with canny / depth / pose maps, strength and window sweeps, fp8 vs GGUF Q8_0 base, VRAM per memory mode | 1,200 | Opus |
| CT5 | IP-Adapter SDXL: CLIP vision loader (HF layout ViT-H), image prep (center/pad/stretch), base projection + plus resampler (plus, plus-face), uncond tokens, decoupled-attention processors installed/restored through the hook, per-block weight types, sigma window, several references with combine and per-image weights, attention mask (region-aware) | CT3 | renders: reference sweep weight 0 / 0.5 / 1, linear vs style_transfer vs composition, plus-face on a portrait, two references combined, mask left half vs right half, IP-Adapter + ControlNet together; processors restored after the run (log: the next plain render equals the baseline hash) | 1,500 | Opus |
| CT6 | IP-Adapter FLUX.1: CLIP ViT-L/14 vision encoder, XLabs v2 projection, double/single-stream image attention processors, weight / FLUX weight types, window, several references, mask on image tokens, offload | CT4, CT5 | FLUX dev renders: weight sweep, two references, mask halves, with a ControlNet; processors restored (baseline hash) | 1,000 | Opus |
| CT7 | Control integration: example graphs (SDXL canny + depth + hires + face detail, SDXL IP-Adapter + ControlNet, FLUX union + IP-Adapter), engine runs through `leaxer run` with registry-detected models, emulated 8 / 12 / 16 GB caps, node catalog sections as built in the contract | CT2–CT6, core registry rules | `leaxer run` transcripts + outputs per example (with the worker-side hook stand-in until lane nodes lands §8), `cargo xtask check-graph` per example, model scan excerpt showing the new kinds/subtypes/archs, wrong-family link refused in `leaxer validate`, peak VRAM table per emulated cap | 600 | Sonnet |

### Lane media

| ID | Package | Needs | Evidence | Size | Model |
|---|---|---|---|---|---|
| MD1 ◆ | Plugin skeleton + ffmpeg layer (discovery, probe, decode pipe with range / nth / resize, encode pipe, audio extract / trim / transcode, cancel kills the child, Windows flags and long paths) + LoadVideo, SaveVideo, PreviewVideo, LoadAudio, SaveAudio, PreviewAudio; frame-batch memory guard | — | through the worker executor (node harness): a real clip with audio loaded with a range and every_nth (frame contact sheet, fps and audio duration printed), saved as mp4 and webm at two qualities (ffprobe JSON, file sizes, frames re-extracted and looked at), audio track preserved and cut to length (ffprobe + waveform PNG), a missing-ffmpeg run with its error, a cancelled encode leaving no child process | 1,400 | Sonnet |
| MD2 | LoadText, PreviewMask, PreviewLatent, CompareImages, CompareVideos (meta roles, poster frames), file meta keys (§5.1) on every output | MD1 | harness runs: text file + pasted text with comment/empty options (outputs printed), mask and overlay PNGs, latent previews of an SDXL and a FLUX latent next to their VAE decodes, compare outputs (pairs and roles listed), two compare videos with ffprobe | 900 | Sonnet |
| MD3 | Media integration: engine runs once core records concrete mimes, meta and `NodeOutputs`; example graphs (video → per-frame ImageScale → SaveVideo with audio; SDXL two seeds → CompareImages; detect mask → PreviewMask); Windows review of every subprocess and path call; widgets/view in the manifest once the SDK supports them | MD2, core outputs + spec, workers SDK + file meta | `leaxer run` transcripts with OutputRecords (mime, size, duration), outputs looked at, `cargo xtask check-manifest` with the new widget kinds and views | 500 | Sonnet |

### Lane app-media

| ID | Package | Needs | Evidence | Size | Model |
|---|---|---|---|---|---|
| AM1 ◆ | GPUI video player: ffmpeg discovery in Rust, ffprobe metadata, decode thread at display size into a frame ring, playback clock, play / pause / seek / scrub / loop / frame step, poster, `RenderImage` swap with `drop_image`, pause when hidden, decoder budget; `media_lab` example (player at node-body size and dock size) | — | screenshots (nested headless compositor, display lock) of playback at several timestamps of a real clip, scrub, loop, 900 / 2000 px × 1.0 / 1.5; frame-pacing and memory readings over a 60 s play (atlas memory flat) | 1,400 | Opus |
| AM2 | Audio: pure-Rust decode (wav, flac, mp3, ogg vorbis), waveform at any width, playback with `cpal` (null sink for evidence), position clock shared with AM1 for A/V sync | AM1 | waveform screenshots of three real files, playback cursor at timestamps (null sink, log of samples delivered), a video with audio staying in sync (clock log) | 900 | Sonnet |
| AM3 | Viewer registry and still viewers: `kind_for`, image / mask / latent-preview, text, JSON tree, value summary (§5.3), size rules from tokens, LOD posters | AM1 | `media_lab` screenshots of every kind at node and dock sizes, both scales | 900 | Sonnet |
| AM4 | Compare elements: images (wipe, side by side, difference with gain, onion skin with opacity), videos (synchronised A/B playback with wipe and side by side, shared transport), `ModeChanged` events | AM2, AM3 | screenshots of each mode with real renders and two real clips, a wipe drag, onion opacity steps, A/B frame-number overlay proving sync at several timestamps | 1,000 | Sonnet |
| AM5 | Integration surface: `NodeMedia` and `MediaViewer` as in contract §10, loader widgets (video, audio, text_file) with pick / drop, in-app evidence once the app and app-panels lanes wire the slot and the Outputs routing | AM4, app node-body slot, app-panels routing | screenshots in the real app: preview and compare nodes inline after a run, loader nodes previewing their file before a run, the Outputs tab showing video/audio/text/compare; until the wiring lands, the same entities in `media_lab` node-sized cards | 700 | Sonnet |

Order per lane: CT1 → CT2 → CT3 → CT4 → CT5 → CT6 → CT7; MD1 → MD2 → MD3; AM1 → AM2 → AM3 → AM4 → AM5.
CT2, MD1, MD2 and AM1–AM4 need no seam; CT3 onward waits for the nodes hook (if it is late, CT2 and the
gate half of CT5 can run first: the gate drives `Guided` with its own denoiser callable as CT1 does).

## 3. Requirement trace

| Requirement | Packages |
|---|---|
| 1 ControlNet SDXL | CT1, CT2, CT3, CT7 |
| 1 ControlNet FLUX.1 | CT4, CT7 |
| 1 hires and detailer paths, low VRAM | CT3, CT4, CT7 (+ nodes / nodes-image region seams) |
| 2 IP-Adapter SDXL | CT5, CT7 |
| 2 IP-Adapter FLUX.1 | CT6, CT7 |
| 3 previews: video, audio | MD1, AM1, AM2 |
| 3 previews: text, any value | core `PreviewText` / `PreviewAny`, AM3 |
| 3 previews: masks, latents | MD2, AM3 |
| 3 inline on node and in Outputs | AM5 (+ app node-body slot, app-panels routing, core `NodeOutputs`) |
| 4 compare images / videos | MD2, AM4, AM5 |
| 5 load/save video and audio, Windows-aware ffmpeg | MD1, MD3, AM1 |
| loader inline previews, Load Text | MD2, AM5 (+ app widgets) |

## 4. Risks and fallbacks

| Risk | Retired by | Fallback |
|---|---|---|
| Residual injection numerics (per-entry batching, union type vectors, sigma windows) | CT1 | union models run one forward per control instead of the multi-condition path |
| The sampler hook lands late | CT1 gate, CT2 | gates keep driving `Guided` directly; nodes ship once the hook lands (same group landing) |
| FLUX XLabs ControlNet has no diffusers converter | CT4 | own module built from diffusers transformer blocks, key map traced from shapes; fail loudly with unmatched keys |
| Attention-processor swaps leak into later runs | CT5 | `restore` in `finally` + baseline-hash check; processors keyed by module name, never global |
| onnxruntime GPU wheels lag the CUDA version of the environment | CT2 | CPU onnxruntime (DWPose on CPU is about a second per image) |
| Large frame batches exhaust RAM | MD1 | memory guard with an actionable message; `every_nth` / `frame_count` / `resize` |
| ffmpeg missing or without libx264 on a user machine | MD1, AM1 | configured path; VP9 webm encode; optional `imageio-ffmpeg` binary in the worker env |
| GPUI frame upload cost with many video nodes | AM1 | display-size decode, four-decoder budget, posters at compact LOD and when culled |
| Audio playback in a headless evidence run | AM2 | null sink (`LEAXER_AUDIO_OUT=null`) with a delivered-samples log; never play on real speakers |
| Spec additions (widgets, view) or output meta land late | MD3, AM5 | plain `file` widgets and per-mime viewers; app probes files |

## 5. Open questions

1. ffmpeg licensing for packaging: builds with libx264 are GPL; Leaxer runs a separate binary and never
   links it. Whether the installer offers a download, and whether `imageio-ffmpeg` stays an optional
   worker dependency, is the maintainers' call.
2. DWPose and the lineart/HED annotators are research-licensed weights in some distributions; the plugin
   ships code only and loads user-provided files.
