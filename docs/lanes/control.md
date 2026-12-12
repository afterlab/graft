# Lane control — notes

Owned by lane control: `python/plugins/leaxer-control` (plugin `leaxer.control`), the group contract
[control-media.md](../contracts/control-media.md) and plan [control-media-plan.md](control-media-plan.md).
Each package agent appends one section: what was built, evidence under `$LEAXER_EVIDENCE_DIR/<package>/`,
deviations, inbox requests handled, open items.

## Scoping — control and media group (2026-12-12)

Built: the contract (nodes and ports of `leaxer.control`, `leaxer.media` and two `leaxer.std` previews,
type decision for video/audio, model kinds and detection rules, conditioning `control` / `ip_adapter`
extras, file metadata keys, preview encodings, the value-summary format, three widget kinds and
`NodeSpec.view`, ffmpeg discovery, the sampler extension seam, the UI media module API) and the plan
(packages CT1–CT7, MD1–MD3, AM1–AM5 with evidence, sizes, models; requirement trace; risks).

Decisions:
- Video in a graph = `Image` batch + `fps`; video/audio on disk = `File<video/*>` / `File<audio/*>`; the
  declared `Audio`/`Video` value types stay product scope (contract §2).
- ControlNet and IP-Adapter ride on conditioning entries (`extras`), applied by sampler extensions that
  lane nodes hosts; model files are `ModelFile<kind>` inputs whose detected arch binds `A`, so wrong-family
  wiring is refused while editing. No new opaque or model-handle types.
- `PreviewText` / `PreviewAny` are Rust nodes in `leaxer.std` (R§4: primitive graphs never start Python).
- Compare mode is a node input (persisted, agent-settable); wipe position and playback are view state.

Inbox requests sent (2026-12-12): nodes (sampling extension hook, `percent_to_sigma`, Sampler `region`),
nodes-image (tile and crop regions), core (registry rules, widgets + `NodeSpec.view`, output meta and
`NodeOutputs`, `PreviewText` / `PreviewAny`, types.md line, `[media]` config), workers (SDK widgets and
views, file meta across the boundary, ffmpeg env), app (node-body media slot, widgets, socket hues,
ffmpeg setting), app-panels (Outputs routing, onion skin, video compare); pointers in media and app-media.

Evidence: none (scoping only; no code, no model run). Observed while scoping: the extra model root's
download marker was absent (annotators, CLIP vision and one FLUX ControlNet still incomplete; the SDXL
ControlNets and SDXL IP-Adapter files were present), so CT1 writes code first and runs its gate after the
marker appears. The core environment has diffusers 0.43 with `ControlNetUnionModel`,
`FluxControlNetModel`, the FLUX transformer's `controlnet_block_samples` / `controlnet_blocks_repeat`
and the UNet's residual inputs; it has neither OpenCV nor onnxruntime (CT1/CT2 add them to the plugin).
The system has an ffmpeg build with libx264, libvpx-vp9, AAC and Opus encoders.

Open items: every package of the plan; the seams above.

## CT1 — SDXL ControlNet end to end (2026-12-12)

**Built** (`python/plugins/leaxer-control`, plugin `leaxer.control`, requires `leaxer.core ^0.1`, environment group `torch`;
uv lock consistent, manifest generated with `python -m leaxer build-manifest .` and parsed by `cargo xtask check-manifest`,
`python -m leaxer check .` clean):

- `loaders/controlnet.py`: header-only detection of SDXL single-type and union ControlNets (diffusers and LDM layouts,
  optional `control_model.` / `controlnet.` prefixes, contract section 3), config from the sibling `config.json` read as JSON
  when its shapes fit the file (union `num_control_type` taken from `task_embedding`; one union release ships a single-type
  config), else the vendored config (`loaders/configs/`, provenance in `SOURCE.md`) with depth per block, hint widths and the
  union type count read from the shapes; a config that does not fit is an error. LDM files go through diffusers'
  `convert_controlnet_checkpoint` plus the pooled-embedding (`label_emb`) mapping the converter leaves out. Meta-device build +
  `load_state_dict(assign=True)`, fp16 by default (bf16 / fp32 selectable), safetensors only. Descriptor = contract section 5.4
  with `key = blake3(loader, file hash, dtype)`, family `sdxl` / `sdxl_union`, layout, config and config source.
- `hint.py`: frame-space hint or mask -> network size: `crop` (cover + trim), `fit` (inside + black padding), `stretch`;
  region cut (frame pixels scaled to map pixels) before fitting; bilinear with antialiasing in float.
- `preprocess/canny.py` + node `Canny` (category `control/preprocess`; `low`, `high`, `resolution`, advanced `device`):
  OpenCV Canny on 8-bit luminance at the chosen short side, resized back to the input size, white on black, same batch.
- `controls.py`: the conditioning data format (below), union type names -> indices, `with_control` / `with_control_all`
  (copies, never mutates), `controls_of`, `models_of`.
- `window.py`: `percent_to_sigma` (uses `ModelSampling.percent_to_sigma` when lane nodes adds it; until then discrete
  schedules at continuous index `(1 - p) * (n - 1)`, flow schedules at shifted `t = 1 - p`, p <= 0 -> +inf, p >= 1 -> 0) and
  `Window` (active while `sigma(end) <= sigma <= sigma(start)`).
- `sdxl_control.py`: `SdxlControls.kwargs(x_in, t, sigma, rows)` — the contract's `Extension.kwargs` signature. Per active
  control of each entry: the ControlNet on that entry's rows with its own context, pooled embedding and `time_ids`; union
  models get a one-hot `control_type` plus `control_type_idx` (one forward per control, the reference's single-condition
  path); residuals x strength x optional mask (resized per residual resolution), summed over stacked controls, zeros on rows
  without control. Rows sharing a control (same model, hint storage, type; e.g. positive and negative of one apply) run in
  one forward. Strength 0 is skipped; no active control -> `{}` (the UNet call is unchanged).
- `tools/gate_support.py`, `tools/gate_sdxl.py` (dev tooling): core nodes on the in-process host (LoadCheckpoint,
  TextEncodeSDXL, LoadImage, VAEDecode, Sampler) plus this plugin's Canny node; sampling drives `sliced_sigmas`,
  `ctx.noise` (a worker `TaskContext` on the host's model manager), `Guided`, `SAMPLERS` and `NoiseSource` with a model
  callable that reuses the core `UnetAdapter` on a thin UNet wrapper adding the residual kwargs; the UNet goes through
  `use_model` (LoRA patch sets apply), ControlNets are model-manager entries pinned with it and unloaded after each render.

**Data format used on `CondEntry.extras`** (contract section 5.4, exactly; CT3 reuses `controls.py`):
`control` = JSON list (a Python list of plain JSON values; a JSON string is also read) of
`{"model": <descriptor>, "family": "sdxl"|"sdxl_union", "strength", "start_percent", "end_percent", "control_type": <int>|null,
"resize": "crop"|"fit"|"stretch", "vae": null}`, plus `control.<i>.hint` = float32 CPU `[B or 1, H, W, 3]` 0..1 in frame space
and optional `control.<i>.mask` = float32 `[B or 1, H, W]`. Union indices: openpose 0, depth 1, hed/softedge 2, canny/lineart 3,
normal 4, segment 5, tile 6, repaint 7.

**Evidence** (`$LEAXER_EVIDENCE_DIR/CT1/`; every image opened and looked at). Main set: an eps SDXL checkpoint of the
Illustrious family (`<sdxl-eps.safetensors>`), `<controlnet-sdxl-canny.safetensors>` (single type, tuned for an anime SDXL
family), `<controlnet-sdxl-union.safetensors>` (eight-type union), `<controlnet-sdxl-tile.safetensors>`; source = a real
landscape photograph (1500x1000, not generated); 1024x1024, seed 20261212, dpmpp_2m / karras, 24 steps, cfg 5, fp16.

- `gate_sdxl.log` — the whole run: descriptors (family, layout, config source, size), hint shapes, every render with latent
  hash, median step time, peak VRAM, UNet calls with residuals and ControlNet forwards, and the timing table.
- `canny-map.png` — Canny node 100/200 at short side 1024 on the photo, 1500x1000 like the source (8.6 % edge pixels).
- `depth-map.png` — depth map of the photo (made by the scratch script `depth.py` with a local Depth Anything V2 small
  annotator; a pre-made map, CT2 builds the node); input of the union depth render.
- `hint-modes.png` — the canny map prepared by `crop`, `fit` (letterboxed), `stretch` (squashed) for 1024x1024 and cut to a
  region (right half of the frame) for 768x1024: all as intended.
- `render-no-control.png`; the core Sampler node with the same inputs gives the same latent hash (6475706436fe0bf5) as the
  gate loop, so the gate samples exactly as the core sampler.
- `render-canny-0.png` — strength 0: hash 6475706436fe0bf5, identical to no control (printed in the log).
- `render-canny-05.png`, `render-canny-10.png` — the photo's layout (ridge on the left, valley and far hills on the right,
  lake low) appears at 0.5 and more at 1.0; this canny model follows edges loosely on this base (union and tile follow them
  closely, below).
- `render-canny-10-window-0-05.png` (active on 11 of 24 steps: composition from the map) and
  `render-canny-10-window-05-1.png` (13 of 24 steps, late only: the base composition with rock detail from the map).
- `render-canny-10-positive-only.png` — control on the positive only (negative rows get zeros): at cfg 5 the residual is
  amplified into a blown-out edge image. This is why the contract gives the negative the same control by default.
- `render-canny-10-mask-left-half.png` — mask = left half of the frame: the left side follows the map, the right side is free.
- `render-union-canny.png` (type canny on the canny map), `render-union-depth.png` (type depth on the depth map) — both
  reproduce the photo's ridge, valley and lake closely, with different surface detail per type.
- `render-tile-06.png` (tile on the photo, 0.6) and `render-canny-07-plus-tile-06.png` (canny 0.7 + tile 0.6 stacked,
  48 ControlNet forwards = two per call): the photo's scene redrawn, rock edges sharper with canny added.
- `contact-sheet.png` — photo, canny map, depth map and all thirteen renders, labelled.
- `residual-differential.log` (+ `differential/` inputs, scratch script `ref_diff.py`, not in the repo) — the gate's own call
  11 (sigma 1.846, t 539; both rows: positive and negative) re-run through ComfyUI's ControlNet imported in-process from the
  read-only reference tree (stubs only for its optional native packages). Per block max abs error, relative error (max error
  / max |ref|) and relative RMS. Worst relative error: single-type canny, ours fp32 vs reference fp32 (TF32 off) 3.3e-6; ours
  fp16 (as rendered) vs reference fp32 1.4e-3, inside the half-precision floor (reference fp16 vs fp32 1.3e-3). Union canny:
  6.5e-6 fp32; 2.8e-3 fp16 vs floor 3.1e-3. The canny file re-written in LDM layout by the reference's key map loads
  through our LDM path (vendored config, converter) and gives bit-identical residuals (error 0).
- Timing and VRAM (median ms per step at batch 2; peak allocated incl. resident weights; the GPU was shared, so step times
  vary by about 10 %): no control 119 ms, 6.74 GiB; one canny control 173-192 ms, 9.48 GiB; union 172-194 ms, 9.59 GiB;
  canny + tile 296 ms, 11.98 GiB. A control costs one ControlNet forward per call (about 55-75 ms here) plus its weights
  (2.3 GiB in fp16).
- `vpred/` — the same gate on a v-prediction zero-terminal-SNR SDXL checkpoint (`<sdxl-vpred.safetensors>`): strength 0 =
  no control = core Sampler node (a2894ffa3a77c5f1), same behaviour; the windows split 19 / 5 steps because karras on a
  zero-terminal-SNR table spends most steps at high sigma (percent is in model time, as the reference defines it);
  `vpred/residual-differential.log` at call 11 (sigma 207.8): fp32 3.2e-6 / 4.6e-6, fp16 within the floor.

**Deviations**
- No sampler hook yet (lane nodes): the gate drives the core pieces with its own callable, as planned; `SdxlControls` already
  has the hook's `kwargs` signature.
- Hints are resampled bilinear with antialiasing in float; the reference upscales hints with nearest-exact. The differential
  feeds both the same prepared hint, so it compares the networks, not the resampling.
- A zero-strength control is skipped but its model is still loaded (9.23 GiB peak in the strength-0 render).
- ControlNet dtype: fp16 / bf16 / fp32; the contract's `fp8_e4m3fn` option is not in the loader yet.
- LDM-layout union files are detected but diffusers' converter does not convert the union parts, so they fail with a clear
  "fits neither config" error (none exist in the wild that I know of; the union release is diffusers layout).

**Inbox**: `control.md` was empty. Sent to nodes: the exact `percent_to_sigma` definition this lane uses, so the core version
matches.

**Open items for CT3**
- Register `SdxlControls` on the nodes hook: `entries()` = `models_of(rows)` -> manager entries with `load_controlnet`;
  `kwargs` as is; pass `region` to the constructor (hint and mask cut per tile / detection; cache is per latent size, so a
  hires pass gets a fresh hint).
- ApplyControlNet node on `controls.with_control_all` and `control_type_index` (auto on a union model is an error; a type on a
  single-type model logs and is ignored); `vae` stays null for SDXL.
- Do not load models whose every control has strength 0; add the `fp8_e4m3fn` dtype (cast-on-call linears).
- Memory modes: ControlNet entries follow the manager (whole-model moves verified here); sequential offload not exercised.
- Registry detection (lane core) should use the rules `detect_controlnet` implements.

**Honest gaps**: `fit` / `stretch` and region cuts are checked as prepared hints, not in renders; masks only in one render;
union types other than canny and depth were not rendered; the vendored union config was not exercised (only the vendored
single-type config, through the LDM copy); Canny ran through the in-process harness, not `leaxer run` (CT7); step times are
from a shared GPU.
