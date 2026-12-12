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


## CT2 — ControlNet preprocessors (2026-12-12)

**Built** (`python/plugins/leaxer-control`, `preprocess/`): nodes DepthMap, Lineart, OpenPose, SoftEdge, TileResample and a polished
Canny (all category `control/preprocess`; `image`, `resolution` short side with 0 = input size and the map resized back,
`device` auto|gpu|cpu advanced; annotators are `ModelFile<annotator>` inputs).

- `common.py`: shared ports, uint8 frame conversion, working-size and per-frame resize helpers, device choice, weights-only
  reader (safetensors, or `torch.load(weights_only=True)`; anything needing code is refused with a message naming the
  offending global; no full unpickling anywhere), model-manager entry per annotator file (key = tag + file hash).
- `depth.py`: Depth Anything V2 through transformers' `DepthAnythingForDepthEstimation` from the HF-layout folder (safetensors +
  JSON config, `local_files_only`, no remote code); input rounded to multiples of 14; depth upsampled to the input size, then
  min-max normalised per image, near = white. Original-layout files are refused with a message.
- `networks.py` (+ `networks_SOURCE.md`): the HED network (Apache-2.0 architecture) and the line-art generator (MIT architecture),
  written to the published weights' tensor names; `lineart.py` (realistic and coarse files share the layout; residual-block count is
  read from the state dict; `invert` = white lines on black) and `softedge.py` (sigmoid of the mean of the five side outputs; safe =
  quantise to {0, 1/2, 1} then Gaussian blur, sigma 1.5 px at a 1024 short side).
- `dwpose/` + `openpose.py`: ONNX person detector (letterboxed 640 input, decode, NMS) and SimCC whole-body pose model (padded box
  crop to the model's aspect, argmax decode), regrouped to the OpenPose body-18 / face-70 / hand-21 orders (neck = shoulder midpoint),
  drawn in the OpenPose colours (limb ellipses at 60 %, coloured joints, HSV hand bones with blue joints, white face dots); the
  extra output `keypoints: String` is OpenPose JSON in the input image's pixel coordinates (an object for one image, an array for a
  batch; switched-off parts are empty lists; invisible keypoints are 0, 0, 0). onnxruntime runs both models: `auto` = CUDA provider
  when installed, else CPU; `gpu` without the provider is a clear error; `cpu` always works. ONNX sessions are manager entries
  keyed by file and provider.
- `tile.py`: downscale by a factor and back up, then blur; the defaults return the image unchanged. `canny.py`: shared ports and
  helpers, `low`/`high` validated, the map is built from the 8-bit luminance as before.
- Dependencies: `onnxruntime-gpu` (linux, windows; carries the CPU provider too) / `onnxruntime` (macOS), `transformers`; `uv.lock`
  regenerated. Manifest regenerated (`python -m leaxer build-manifest .`, `python -m leaxer check .`, `cargo xtask check-manifest`
  all clean), `cargo build --workspace` passes.
- Gate: `tools/gate_preprocess.py` (in-process node host, same path as the worker; CPU and GPU, first run with model load and a warm run).

**Evidence** (`$LEAXER_EVIDENCE_DIR/CT2/`; every sheet opened and looked at). Inputs: a street photograph with several people (810x1080),
a studio portrait (512x600) and an anime-style SDXL render from earlier evidence (1152x1152); resolution 1024 everywhere. Annotator files:
`<depth-anything-v2-small>` (HF layout), `<lineart-realistic.pth>`, `<lineart-coarse.pth>`, `<hed.pth>`, `<dwpose-detector.onnx>`, `<dwpose-pose.onnx>`.

- `canny-sheet.png`, `depth-sheet.png`, `lineart-sheet.png`, `lineart-coarse-sheet.png`, `softedge-safe-sheet.png`, `softedge-raw-sheet.png`,
  `tile-sheet.png` (4x down, blur 2), `openpose-sheet.png`: input, GPU map, CPU map per row, timings in the labels. CPU and GPU maps agree
  visually (depth, lineart, HED: no visible difference; numbers differ only by float noise).
- `gate-preprocess.log`: first and warm timings per node, device and image. Warm times, ms (GPU / CPU): Canny 2-9 / 1-8 (CPU only);
  depth small 54-86 / 1800-2900; lineart realistic 40-49 / 1600-2000; lineart coarse 41-52 / 1600-2050; HED safe 28-43 / 1200-1460 (raw
  similar); tile 5-11 (CPU only); OpenPose (two ONNX models) 48-97 / 565-660. The first GPU run of a node includes loading the weights
  (depth 1.8 s, the others under 200 ms); the GPU was shared.
- `openpose-keypoints-excerpt.json` (full files `openpose-*.json`): four people in the street photo, one in each other image; face 70
  entries (68 predicted, 2 pupils zero), hands 21 each. `openpose-sheet.png`: body colours, eyes/ears, hands and face as in the OpenPose
  convention; people in the street photo found and placed over the right figures. The anime render gets a full-body skeleton including
  legs that the picture hides (the model extrapolates; confidence thresholds are the usual 0.3); the bust portrait gets face, shoulders
  and arms only.
- `refused-pickle.log`: a scratch pickle holding a custom class (and a callable via `__reduce__`) refused by Lineart and a whole-model
  pickle refused by SoftEdge, both with the "never executed" message; the callable did not run.
- `manifest-check.txt`: `cargo xtask check-manifest`, `python -m leaxer check`, `build-manifest` (hash ea20d96f7a57).

**Deviations**
- The input of the DWPose pose model is fed RGB (compared with BGR on the three images: mean body confidence is equal on the portrait, higher with RGB on the anime render (0.49 against 0.42) and mixed per person on the street photo; the reference normalisation is RGB-ordered).
- HED safe mode: the reference's exact blur parameters are not in the contract; quantisation levels {0, 0.5, 1} and a Gaussian blur are
  this lane's reading of "quantise + blur"; raw mode is available.
- Drawing line widths grow with the working canvas above 768 px (the reference draws at fixed widths on a ~512 px canvas) so a 1024+
  map keeps visible bones.
- Lineart realistic vs coarse is chosen by the file; the node cannot tell them apart (same layout), so no subtype is checked (core's
  registry leaves the standard names without a subtype, see the inbox note below).
- `onnxruntime-gpu` replaces the CPU wheel on Linux/Windows; its CUDA provider ran the detector and the pose model on the GPU here
  (torch's CUDA 13 libraries were enough). Where CUDA libraries are missing it fails at session creation with onnxruntime's message.
- The depth map is normalised after resizing back to the input size (not at the working size).

**Inbox**: the one item in `control.md` was core's status note (K8). Handled: contract section 3 now states the name-based subtype
rule for annotator files; no request needed action here.

**Open items**: CT3 wires ApplyControlNet; `control_type` lines for union models are not touched here. A pose preview of a multi-person
frame at very small resolution is unchecked.

**Honest gaps**: batches larger than one were not run (the loops are per frame; batch 2 is untested); only the small Depth Anything
variant exists locally; HED and lineart were compared by eye, not numerically against a reference implementation; DWPose was not
compared against the reference keypoints numerically; no run through `leaxer run` (CT7); no memory-pressure test of the manager
entries (peak VRAM of the depth node 0.8 GiB, lineart and HED about 1.2 GiB at 1024); the CUDA onnxruntime build was only verified
in the dev environment.

## CT3 — ControlNet in the real sampler paths (2026-12-12)

**Built** (`python/plugins/leaxer-control`; merged lane/nodes, lane/nodes-image and lane/core first, all clean):

- `sampling.py`: the `control` sampler extension. `control_factory(info, rows)` returns None when no control on any row has a
  non-zero strength (a plain render is untouched and loads no ControlNet); otherwise `ControlExtension`: `entries()` = one
  manager entry per distinct ControlNet descriptor (materialised through the registered loader), joined to the UNet's use
  scope; `install()` binds the live modules to `SdxlControls` with the run's region, a compute dtype per ControlNet and the
  UNet dtype for the residual sums; `kwargs()` = batch-aligned residuals per call (zeros for rows without control, empty
  when nothing is active, windows by `percent_to_sigma`); `restore()` logs forwards / calls / hint sizes and drops the
  per-run state. FLUX models or FLUX ControlNet families are refused (CT4). `register_control()` registers on
  `leaxer_core.sampling.extensions` when it exists (`REGISTERED`).
- `apply.py`: ApplyControlNet per contract 4.2 (A bound by `control_net`, optional negative / vae / mask, control_type with the
  union names, resize, dtype); it reads only the file header (descriptor) and appends the control with `with_control_all`
  (5.4); chaining stacks; it refuses to run when the core sampler has no hook (a control would be silently ignored).
- `loaders/controlnet.py`: dtype `fp8_e4m3fn` (linear weights stored in fp8 through `loading.quant.load_quantized`, cast to
  fp16 per call by `CastLinear`; the rest fp16); descriptor bytes count fp8 linears at one byte. `sdxl_control.py`: compute
  dtype per ControlNet, residual sums in `out_dtype` (the UNet's), prepared hint sizes recorded.
- `tools/seam_shim.py`: gate-only stand-in for the contract 8 hook (lane nodes has not landed it): the `extensions` API,
  `sample(region=)` wrapping `run.sample` without copying it, extension entries in the same `ctx.models.use`, install /
  restore, sigma and residual merge into the UNet call, the TiledUpscale tile rectangle as region and `region_scope` for
  the detailer's `CropToMask.crop -> Sampler.region`. Turns itself off once the real module exists.
- `tools/gate_ct3.py` + `gate_ct3_support.py`: the gate (sections base, one, stack, union, hires, fp8, tiled, face, modes,
  leak) on real core nodes through the worker executor (in-process node harness, as nodes-image's N7/N8 gates), the
  FaceDetailer file node by node through nodes-image's `GraphRun`, a tap on hint preparation. Run:
  `PYTHONPATH=../leaxer-detect/src:../leaxer-detect/.venv/lib/python3.13/site-packages flock "$LEAXER_GPU_LOCK" .venv/bin/python -m
  leaxer_control.tools.gate_ct3 --ckpt <sdxl.safetensors> --canny-cn <controlnet-sdxl-canny> --union-cn <controlnet-sdxl-union>
  --tile-cn <controlnet-sdxl-tile> --depth-model <depth-anything-v2-small> --photo <photo> --faces <multi-face.png> --detector
  <face-detector.pt> --sam <sam.pth> --out <dir>` from the plugin folder (the detect environment made with `uv sync --frozen`).
- Manifest regenerated (7 nodes, manifest_hash 6e0969a90646); contract 4.2 dtype row (+ fp32) and an "as built" note; 9's
  nodes fallback names the stand-in. `cargo build --workspace` passes after the lane/core merge.

**Evidence** (`$LEAXER_EVIDENCE_DIR/CT3/`, every image opened and looked at; SDXL eps checkpoint of the anime family,
896x1152, seed fixed, dpmpp_2m / karras 24 steps, cfg 5; sampler hook = the gate stand-in):

- `gate-ct3-console.log` (`gate_ct3.log` the same lines): the whole run with every node's worker log lines, times and peak VRAM.
- `input-photo.png`, `map-canny.png`, `map-depth.png`: a street photo and its maps from the Canny and DepthMap nodes.
- `render-plain.png`: baseline Sampler render (latent 891d38808e0fab31).
- `render-canny.png`: one control (canny 0.8, both sides): the two walking figures, the far-right walker and the street layout
  of the photo appear; 24 ControlNet forwards over 24 UNet calls, hint prepared at 896x1152; 4.3 s, peak 9.45 GiB.
- `render-stack-canny-depth.png`: canny 0.6 chained with union typed depth 0.6 (entries carry two controls; 48 forwards over
  24 calls; peak 11.89 GiB): figures and a bus where the photo has one. `render-union-depth.png`: the depth control alone.
- `render-union-canny.png`: union model with control_type canny. Log: control_type auto on the union model refused with the
  list of types; control_type depth on a single-type model ignored with an Info line (stored type null).
- `render-hires-canny.png` / `render-hires-plain.png`: LatentUpscale 1.5x (112x144 -> 168x216) and a second Sampler at
  denoise 0.5 with the same conditioning; the log shows the hint re-prepared at 1344x1728; the controlled hires keeps the
  controlled composition, the plain one the plain composition.
- `render-canny-fp8.png`: the same control with dtype fp8_e4m3fn: the same picture with small changes (mean abs difference
  4.27/255 against fp16; a background figure differs).
- `tiled-2x-no-control.png`, `tiled-2x-tile-control.png`, `tiled-compare.png`: TiledUpscale 2x (1792x2304, 6 tiles, denoise
  0.6) of the canny render; the tile ControlNet's hint is the image itself, cut per tile (log: 960x832+0+0 ... 960x832+832+1472
  of 1792x2304, each prepared at its tile size). At this denoise the uncontrolled tiles invent new content (arches, a crowd
  where a wall was); the tile-controlled ones keep the source. 16.3 s / 24.4 s, peak 13.1 / 15.4 GiB.
- `face-*.png`, `face-compare.png`, `face-zoom.png`: the FaceDetailer file (detector, SAM, split, grow, crop, encode, noise
  mask, Sampler at denoise 0.6, decode, stitch) on the three-face image: without control, with a canny control (0.9) cut to
  each detection (regions 437x437+88+191, 427x427+396+145, 446x446+726+95; the hint crops in face-compare.png sit exactly on
  each face), and the same control with no region (the whole frame squeezed into every crop). Mean change to the source
  2.06 / 1.65 / 3.04 of 255. face-zoom.png: uncontrolled faces drift (face 0's eyes and jaw change), region-cut control keeps
  each face's geometry, the squeezed map ghosts other faces' edges into each face.
- `render-mode-gpu.png`, `render-mode-model_offload.png`, `render-mode-sequential_offload.png`: the stacked controls under each
  memory mode, every model on the CPU before each run: peak VRAM 10.32 / 10.32 / 4.94 GiB, 8.3 / 9.9 / 31.1 s; manager log: UNet
  and both ControlNets moved in together (model_offload: all three back after the call; sequential: diffusers group
  offloading on the UNet and both ControlNets); identical latents in all three modes (78b03a49aafdf75a).
- Leak check (log, last section): a plain render after all controlled ones, the tile and face runs and the three modes gives
  the baseline latent again (891d38808e0fab31, IDENTICAL).
- `arch-wiring.txt` (`arch-check-main.rs.txt`: the scratch program, not repo code): through the real engine facade with the
  core and control plugin folders and the registry's model scan: the six ControlNet files with kind / subtype / arch (sdxl,
  sdxl_union, flux_xlabs, flux_diffusers); ApplyControlNet's `A` bound from `control_net`; SDXL ControlNet on SDXL
  conditioning validates clean and `can_connect` = Exact; on FLUX conditioning `validate` gives `type.arch` "architecture
  mismatch: expected Conditioning<sdxl>, found Conditioning<flux1>", the session's `can_connect` = No(Arch ...), and the
  editor's Connect transaction is refused with the same message.
- `manifest-check.txt`: build-manifest, `python -m leaxer check`, `cargo xtask check-manifest`.
- `contact-sheet.png`: inputs and every render, labelled.

**Deviations**
- The sampler hook and the region wiring are lane nodes' and nodes-image's; they have not landed, so every render above runs
  through the gate stand-in (`seam_shim`), not the real hook. ApplyControlNet refuses to run in a real worker until the hook
  exists, so nothing here ran through `leaxer run` or `run_node`.
- Tile region = the padded tile rectangle; TiledUpscale reflect-pads the tile to a multiple of 8, so the hint is resized by at
  most 7 px over about 960 px.
- dtype gains `fp32`; an unwired `negative` gives a null `negative` output; ApplyControlNet declares `models: [control_net]`.
- gpu and model_offload have the same peak (both hold the whole modules during the call; they differ after it).
- During the hires VAE decode (1344x1728) the CUDA caching allocator printed one "allocation failed with OOM" warning (the
  process held the UNet, two ControlNets, the encoders and the VAE resident in gpu mode plus its cache); the allocation was
  retried after the cache was released, no error, the image is complete. (The claim first written here, that this does not
  arise under `auto`, was wrong: the CT3 gap pass below measured it. `auto` behaves as `gpu` here; the offload modes avoid it.)

**Inbox**: `control.md` had no open request. Re-requested (still missing at lane/nodes e9d83b0): nodes, the contract 8 hook
with the stand-in as a reference; nodes-image, the tile / crop region wiring (blocked on nodes).

**Open items**: the real hook (nodes) and region wiring (nodes-image), then re-run this gate unchanged (the stand-in switches
off) and CT7's `leaxer run` examples; FLUX ControlNets (CT4).

**Honest gaps**: not evidenced through the real hook or a real worker / `leaxer run` (see above); SamplerAdvanced not
exercised; ApplyControlNet's `mask` and the `fit` / `stretch` resize modes not rendered in CT3 (masks were rendered in CT1's
gate); fp8 rendered once, no differential; peak VRAM on the real card only (no emulated caps); host RAM of the gate process
not measured; pinned host memory after the sequential run is not released by the gate.

## CT3 gap pass (2026-12-12)

Review gaps of CT3 and what this pass did about each:

1. **ControlNet on the real sampler hook: still BLOCKED.** lane/nodes is unchanged at e9d83b0 (no
   `sampling/extensions.py`, no `sample(region=)`, no kwargs merge, no `percent_to_sigma`, no `region` input), and its
   worktree has no work in progress. The hook belongs to lane nodes; this lane must not write it. Every render of this pass
   again ran through the gate stand-in (`seam_shim`, the console's first line says so). CT3 cannot be accepted or landed until
   the gate runs unchanged on the real hook (the stand-in switches itself off then). Status line appended to the nodes inbox.
2. **No `python -m leaxer_worker.run_node` render: still BLOCKED** by 1 (ApplyControlNet refuses in a real worker on purpose).
3. **nodes-image region wiring (TiledUpscale tile rects, FaceDetailer `CropToMask.crop -> Sampler.region`): still BLOCKED** on
   lane nodes' `sample(region=)`; the request stays open in the nodes-image inbox. The tiled and face evidence of CT3 still
   shows the emulated wiring, not the shipped `tiled/run.py` / `face_detailer.leaxer.json`.
4. **Closed (in-package, through the node, gate stand-in hook):** new gate sections `mask`, `resize`, `advanced` in
   `tools/gate_ct3.py` render ApplyControlNet's `mask` input and the three `resize` modes through the node, and drive
   SamplerAdvanced with a control.
5. **Tested, and the earlier claim was wrong:** new gate section `oom` runs, per memory mode with every model on the CPU at
   the start, a stacked (canny 0.6 + union depth 0.6) first pass, LatentUpscale 1.5x, the hires pass at denoise 0.5 and the
   1344x1728 VAEDecode, and reads the CUDA allocator's `num_alloc_retries` / `num_ooms` around the decode. Result:
   gpu 1 retry, **auto 1 retry** (auto picks the gpu level because UNet and both ControlNets fit, so they stay resident:
   9.91 GiB allocated, 15.76 GiB reserved before the decode, decode peak 15.18 GiB), model_offload 0 retries (0.11 GiB
   allocated before the decode, peak 5.53 GiB), sequential_offload 0 retries (peak 5.40 GiB). OOM errors 0 in every mode; the
   warning is the allocator flushing its cache and retrying, the images are complete and look the same in all four modes.
   Information sent to the workers inbox (memory manager's `auto` reserve vs a large decode).

Run (same arguments as CT3, without the face inputs): `... -m leaxer_control.tools.gate_ct3 ... --only one,mask,resize,advanced,oom,leak`.

**Evidence** (`$LEAXER_EVIDENCE_DIR/CT3/gap-pass/`; every image opened and looked at; same checkpoint, seed and sampler as CT3;
sampler hook = the gate stand-in):

- `gate-console.log`: the whole run incl. stderr (the two allocator warnings appear in the gpu and auto decodes only);
  `gate_ct3.log`: the gate's own lines; `gpu-before.txt`: VRAM used by others before the run (3.1 GiB).
- `render-plain.png`, `render-canny.png`, `input-photo.png`, `map-*.png`: base again (baseline latent 891d38808e0fab31, canny
  8665f47c84d385cc, as in CT3).
- `render-mask-left.png`, `render-mask-right.png`, `mask-compare.png`: canny 0.8 with a frame-space mask on the left / right
  half. Left mask: the two walking figures of the map appear on the left, the right half is free (tree, awning); right mask:
  the right walker and the right side follow the map, the left side is free. Mean abs diff to the unmasked canny render:
  masked half 37.2 / 28.5 of 255, unmasked half 61.1 / 67.7.
- `map-canny-wide.png` (a 810x540 band of the canny map), `hint-resize-{crop,fit,stretch}.png`, `render-resize-*.png`,
  `resize-compare.png`: the hint as the node path prepared it for the 896x1152 latent: crop covers and trims the sides (1146 of
  1152 rows with edges), fit letterboxes with black bars (597 rows with edges; the render keeps the figures in the middle band
  and invents sky and pavement above and below), stretch fills the frame and elongates the figures.
- `render-advanced-canny.png`: SamplerAdvanced 0-end with the control gives the same latent as Sampler (8665f47c84d385cc,
  IDENTICAL). `render-advanced-control-first-half.png` / `-second-half.png`: steps 0-12 / 12-24 split with the control on one
  half (log: 12 ControlNet forwards over 12 UNet calls on the controlled half, none on the other): control on the first half
  keeps the controlled composition, on the second half only the plain composition remains.
- `oom-hires-{gpu,auto,model_offload,sequential_offload}.png`: the hires decodes of section 5 (same latent 89bd4de3d747df61 in
  every mode).
- `contact-sheet.png`: inputs and every render of this pass, labelled. Leak check: plain after everything = baseline (IDENTICAL).

**Honest gaps**: 1-3 above (blocked on lanes nodes / nodes-image); mask tested with hard half masks only (no feathered mask,
no mask batch); the oom figures are for this card with 3.1 GiB held by other processes; host RAM not measured.

## CT3 gap pass 2 (2026-12-12)

Review gaps and what this pass did about each:

1. **ControlNet on the real sampler hook: still BLOCKED (lane nodes).** lane/nodes is still at e9d83b0 with a clean worktree:
   no `sampling/extensions.py`, no `sample(region=)`, no adapter sigma / kwargs merge, no `ModelSampling.percent_to_sigma`,
   no `region` input on Sampler / SamplerAdvanced. The hook is lane nodes' file set; this lane must not write it. Every render
   of this pass again ran through the gate stand-in (`seam_shim`; each console's first line says so). Status appended to the
   nodes inbox (third time).
2. **No `run_node` / real-worker render: still BLOCKED** by 1 (ApplyControlNet refuses without the hook, on purpose).
3. **TiledUpscale tile rects and `CropToMask.crop -> Sampler.region`: still BLOCKED** (lane nodes-image, which needs 1 first).
   The CT3 tiled / face evidence remains the gate's emulation of that wiring.
4. **Closed: feathered masks and a mask batch** (new gate sections `feather`, `maskbatch`; masks reach the network through
   ApplyControlNet's `mask` input, the hint tap now also records each mask as prepared for the latent frame).
   - Feather: the hard left-half mask, the same mask through the core `MaskFeather` node (radius 96) and a left-to-right ramp
     1 -> 0. As received by the control (896x1152): hard = 2 px transition, feathered = 184 px between 0.02 and 0.98 centred
     on x=448, ramp = 860 px; band means match the input masks. Renders: hard and feathered keep the two walking figures of the
     map on the left and leave the right free; the ramp keeps the left figures and lets the right drift (a bus appears).
   - Batch: a latent batch of 2 with the mask batch [left, right] gives row 0 bit-identical to the [left]-repeated run's row 0
     and row 1 bit-identical to the [right]-repeated run's row 1; a mask batch of 3 on a latent batch of 2 is refused
     ("the control mask has a batch of 3 but the latent has 2 (a batch of 1 repeats)").
5. **OOM, re-measured:** section `oom` now records VRAM held by other processes (nvidia-smi: total used minus this process),
   host RAM per mode (RSS, peak RSS since the mode started via `clear_refs`, pinned host memory from torch's caching host
   allocator), allocator retries and caught torch OOMs per decode, a tiled decode (512/64) next to the full one in gpu and
   auto, and runs on emulated smaller cards (`--vram-cap-gib`: the manager's budget plus torch's per-process fraction, so
   other processes' VRAM does not change the result). Every sampler and decode in the gate now goes through the host's
   behaviour: an `out_of_memory` failure in auto mode is retried once with `hints.oom_retry`.
   - Real card (other processes held 2.9 GiB): gpu and auto: 0 retries this time, decode peak 15.18 GiB. The earlier pass's
     1 retry came after more sections had filled the cache: the retry depends on cache state, not on the mode.
   - 16 GiB emulated: decode succeeds in every mode; gpu 20 allocator retries / 18 caught torch OOMs inside the decode,
     auto 2 retries; offload modes 0-1.
   - 12 GiB emulated: **real OOM errors.** gpu: VAEDecode 1344x1728 fails (CUDA OOM, UNet + both ControlNets + encoders
     resident). auto: the same failure, then the host's `oom_retry` succeeds (the manager offloaded the unpinned models).
     model_offload and sequential_offload: no error.
   - 8 GiB emulated: auto fails even on the base 896x1152 decode (UNet + text encoders resident, the reserve is 0.8 GiB),
     retry succeeds. Stacked controls: gpu fails ("cannot fit union ControlNet ... every resident model is in use", correct
     for an explicit gpu mode); **model_offload fails the same way** (UNet and both ControlNets are pinned together in one
     use scope, so moving them one at a time cannot help); auto picks model_offload first (the largest model fits), fails,
     and only the host's retry (sequential) renders, for both passes. sequential_offload renders at 5.3 GiB peak.
   - Tiled decode: 0 retries and 0.87-10.5 GiB peak in every case, same picture (mean diff 1.1/255 to the full decode, no
     visible seam at 1:1). All full decodes across caps and modes give the same picture (mean diff <= 0.05/255).
   - Host RAM: gpu / auto / model_offload keep the gate at about 11-14 GiB RSS; sequential_offload pins 9.5 GiB of host
     memory (UNet + two ControlNets) and RSS reaches 23.5 GiB; after auto escalated to sequential on 8 GiB, pinned 14.6 GiB
     and RSS 28 GiB. The pinned buffers are not returned after the mode ends.
   These are memory-manager and VAEDecode behaviours (lanes workers and nodes), not control code: requests with these numbers
   appended to the workers inbox (auto workspace headroom, model_offload for jointly pinned entries, pinned host memory) and
   the nodes inbox (VAEDecode workspace estimate / automatic tiling).

Run: `... -m leaxer_control.tools.gate_ct3 <CT3 arguments> --only one,feather,maskbatch,oom,leak` (real card) and
`--only oom,leak --vram-cap-gib 16|12|8`.

**Evidence** (`$LEAXER_EVIDENCE_DIR/CT3/gap-pass-2/`; every image named here opened and looked at; same checkpoint, seed and
sampler as CT3; sampler hook = the gate stand-in):

- `full/gate-console.log`, `full/gate_ct3.log`: the real-card run (feather, maskbatch, oom, leak); `full/gpu-before.txt`:
  VRAM and processes before the run.
- `full/feather-compare.png`: the three masks and their renders next to the unmasked canny render;
  `full/render-mask-{hard-left-half,left-half,ramp-1-0-left-to-right}.png` the renders alone.
- `full/maskbatch-compare.png`: both rows of the three batch-2 runs; `full/render-maskbatch-*.png` each row alone.
- `full/oom-hires-{gpu,auto,model_offload,sequential_offload}.png`, `full/oom-hires-{gpu,auto}-tiled.png`: the hires decodes.
- `cap16/`, `cap12/`, `cap8/`: console logs, gate logs, gpu-before and hires decodes of the emulated cards (`cap8` has no
  gpu / model_offload image: those modes failed with out_of_memory, as logged).
- `oom-compare.png`: real-card gpu, real-card tiled, 16 GiB gpu, 12 GiB auto (after the retry), 8 GiB auto (after the
  retry), 8 GiB sequential: the same picture. `decode-tiled-crop.png`: 512 px 1:1 crops, full vs tiled decode.
- Leak check in every run: the plain render after everything equals the baseline latent (891d38808e0fab31).

**Honest gaps**: 1-3 above stay blocked on lanes nodes and nodes-image, so ControlNet in the real sampler, a `run_node` render
and the shipped tiled / face wiring are still not evidenced. The OOM findings are reported, not fixed (they are in other
lanes' files). The emulated caps limit this process only; the real card was not shared with a real second workload.


## CT4 — FLUX.1 ControlNet (2026-12-12)

**Built** (`python/plugins/leaxer-control`; lane/control already contained lane/nodes, lane/nodes-image and lane/core; lane/nodes is
still at e9d83b0 without the section 8 hook):

- `loaders/flux_controlnet.py` + `loaders/flux_keys.py`: header-only detection of `flux_xlabs` (`input_hint_block` + reference
  `double_blocks` + `controlnet_blocks`) and `flux_diffusers` (`controlnet_x_embedder` + `transformer_blocks`; `modes` from
  `controlnet_mode_embedder`), optional prefixes. XLabs files become diffusers' `FluxControlNetModel` built from FLUX transformer
  blocks with a pixel `input_hint_block` and 2x2 hint patches; the key map (fused qkv / single `linear1` split, hint convs matched by
  order) is checked against the meta-built module: every unmatched file tensor, unfilled module tensor and shape mismatch is listed in
  a `ModelLoadError`. Config from the shapes (XLabs) or the sibling `config.json` read as JSON when it fits (diffusers), else shapes.
  dtype `bf16` default, `fp16`, `fp32`, `fp8_e4m3fn` (linears stored fp8, `CastLinear` to bf16 per call). `loaders/__init__.py`:
  `describe_controlnet` dispatches SDXL / FLUX on the header, `compute_of` gives a descriptor's compute dtype.
- `flux_control.py`: `FluxControls.kwargs` (the hook's signature): per active control group the ControlNet runs on its entry's rows
  with the transformer's inputs (packed latent, T5, pooled, model time, ids, the entry's dev guidance; `controlnet_mode` for union
  files with an embedder); outputs expanded to 19 double / 38 single blocks (XLabs `i % n` as the reference repeats the tuple;
  diffusers `i // ceil(19 / n)`), x strength x mask on the token grid, summed over stacked controls; untouched blocks share one zero
  tensor; no single-block key when nothing touches them; `controlnet_blocks_repeat=False`. `encode_latent_hints`: diffusers-layout hints
  are cut to the region, resized per `resize` to the sampling size, VAE-encoded (mean) and packed once per run, before the network
  and ControlNets are placed.
- `control_base.py`: what SDXL and FLUX share (entry parsing, windows, grouping, pixel hints, masks); `sdxl_control.py` now builds on it
  (SDXL latents re-checked bit-identical, below). `sampling.py`: the factory routes `flux1*` models to FLUX families and SDXL to SDXL
  families (anything else refused). `apply.py`: FLUX files, `vae` required for diffusers-layout files (error names the port) and
  stored as the control's VAE descriptor, FLUX union modes (`controls.FLUX_UNION_MODES`: canny 0, tile 1, depth 2, openpose 4).
  `tools/seam_shim.py`: the stand-in now passes FLUX kwargs (lists summed per block) and reports the transformer's compute dtype.
- `tools/gate_ct4.py` + `gate_ct4_support.py`: the gate (sections base, xlabs, union, stack, fp8, embedder, modes, leak, gguf). Run from the
  plugin folder: `flock "$LEAXER_GPU_LOCK" .venv/bin/python -m leaxer_control.tools.gate_ct4 --dev <flux1-dev-fp8.safetensors> --gguf
  <flux1-dev-Q8_0.gguf> --clip-l <clip_l.safetensors> --t5 <t5xxl-fp8.safetensors> --ae <ae.safetensors> --xlabs-canny
  <controlnet-flux-xlabs-canny.safetensors> --xlabs-depth <controlnet-flux-xlabs-depth.safetensors> --union
  <controlnet-flux-union/diffusion_pytorch_model.safetensors> --depth-model <depth-anything-v2-small> --pose-det <dwpose-det.onnx>
  --pose-model <dwpose-pose.onnx> --photo <photo> --out <dir> --scratch <dir>`.
- Contract: 4.2 dtype row (bf16 for FLUX) and an "as built (CT4)" note; 8 records the two expansions. Manifest regenerated
  (7 nodes, manifest_hash c5a4f433ae56: ApplyControlNet descriptions); `cargo build --workspace` passes.

**Evidence** (`$LEAXER_EVIDENCE_DIR/CT4/`; every image named here opened and looked at; FLUX dev, fp8 file (`<flux1-dev-fp8.safetensors>`),
T5 fp8, 1024x1024, euler / simple 20 steps, guidance 3.5, seed 20261212, no CFG; the street photo of CT2/CT3 as input; sampler hook = the
gate stand-in, every console starts with that line; 2.9 GiB of VRAM held by other processes):

- `gate-console.log` / `gate_ct4.log`: the whole run with every node's log lines, latent hashes, network calls, median ms per call,
  peak VRAM; `host-before.txt`: free RAM and nvidia-smi before the run.
- `input-photo.png`, `map-canny.png`, `map-depth.png`, `map-pose.png`: the input and the Canny, DepthMap and OpenPose node maps.
- `render-plain.png`: no control (latent be52b1173728a19f). `render-xlabs-canny-0.png`, `render-xlabs-depth-0.png`: strength 0 = the same
  latent hash (IDENTICAL, no ControlNet loaded).
- `render-xlabs-canny-{0.6,1}.png`, `render-xlabs-canny-1-window-0-0.5.png`, `xlabs-canny-sweep.png`: the photo's layout (bus across the
  frame, two figures, bollards, paving) at 0.6, closer at 1 with XLabs' typical over-sharpened texture; the 0-0.5 window (11 of 20
  steps) keeps the composition and cleans the detail. Same for depth: `render-xlabs-depth-{0.6,1}.png`,
  `render-xlabs-depth-1-window-0-0.5.png`, `xlabs-depth-sweep.png`.
- `render-union-{canny,depth,pose}.png`, `union-maps.png`: the diffusers-layout union file (no mode embedder), 0.7 on 0-0.8 (17 of 20
  steps), hint VAE-encoded at 1024x1024 (4096 tokens): canny reproduces the bus livery and both figures closely, depth the figures and
  the bus volume, pose the three people's poses with a free background. Log: without `vae` refused naming the port; `control_type`
  ignored with an Info line.
- `render-stack-canny-depth.png`: XLabs canny 0.6 chained with union depth 0.6 (entries carry both; residuals summed per block).
- `render-xlabs-canny-1-fp8.png`: fp8 ControlNet storage (709 MiB instead of 1418): the same picture as bf16, mean abs diff 5.30/255.
- Mode embedder (log only; `render-union-modes-synthetic.png`): no such file exists locally, so the gate writes a small synthetic
  diffusers-layout union file (one double + one single block, 10 modes, diffusers' zero-initialised residual layers) to scratch:
  `control_type` auto and segment refused with the list, depth stored as mode 2, the sampler runs it with `controlnet_mode` through 19
  double + 38 single block expansions, and the zero residuals leave the latent IDENTICAL to the plain render.
- `render-mode-{gpu,model_offload,sequential_offload}.png` (the stacked controls, every model on the CPU first; peak VRAM / median
  ms per step / sampler s / host peak RSS): gpu 17.75 GiB / 725 / 15.9 / 23.1 GiB; model_offload 17.58 / 725 / 19.1 / 23.5;
  sequential_offload 1.99 / 941 / 26.6 / 44.3 GiB (25.7 GiB pinned host memory, not released after the mode). Latents IDENTICAL in all
  modes; the sequential decode differs from the gpu one by mean 0.13/255 (VAE decoded under group offloading). Plain step: 628 ms;
  one XLabs control 654 ms; one union control 699 ms.
- `render-plain-after.png`: plain after every controlled render = baseline (IDENTICAL).
- `gguf-render-{plain,xlabs-canny-1,union-depth}.png`, `fp8-vs-gguf.png`: Q8_0 GGUF base (`<flux1-dev-Q8_0.gguf>`) with the same controls:
  plain differs from fp8 (11.7/255, a different but similar picture), with XLabs canny 3.6/255 and union depth 5.3/255 (the control
  pins the composition); peak 12.8 / 14.2 / 16.9 GiB.
- `residual-differential.log` (scratch script `ref_diff.py`, not in the repo): ours vs ComfyUI's FLUX ControlNet imported in-process
  from the read-only reference tree (its fused-kernel package stubbed, its eager RoPE used), 512x512 inputs, all 19 expanded blocks:
  XLabs canny fp32 worst relative error 2.0e-7, union 1.9e-6; ours bf16 vs reference fp32 4.0e-2 / 1.8e-1 against the reference's own
  bf16 floor 3.7e-2 / 1.8e-1. The expansions match the reference block for block.
- `keymap-report.log` (scratch `keymap_report.py`): both real headers fill the module exactly; one tensor removed, renamed or reshaped
  is refused with the unmatched / unfilled / shape list.
- `sdxl-regression/` (`gate-console.log`, renders, `contact-sheet.png`): CT3 gate `--only base,one,stack,leak` after the refactor: baseline
  891d38808e0fab31, canny 8665f47c84d385cc, stacked 78b03a49aafdf75a, union depth 3f0e5a0680e03bd6, all equal to CT3's hashes.
- `contact-sheet.png`: inputs and every render, labelled. `manifest-check.txt`: build-manifest, check, check-manifest, cargo build.

**Deviations**
- No sampler hook (lane nodes): every render ran through `seam_shim`, now FLUX-aware; nothing ran through `run_node` or `leaxer run`.
- Union files with a mode embedder: evidenced with a synthetic zero-residual file only (none available); the mode table follows the
  published FLUX union ordering and covers four of this node's type names.
- Hints resample bilinear with antialiasing (CT1 decision); the differential feeds both sides the same prepared hint.

**Inbox**: `control.md` had one item (K8, annotator subtype names): already recorded in contract section 3, nothing left to do.
Sent: workers (sequential-offload pinned host memory 25.7 GiB / peak RSS 44.3 GiB with FLUX + two ControlNets; auto-mode decode
retries), nodes (hook status, fourth notice, plus what the hook must do for the FLUX adapter; VAEDecode retries).

**Open items**: the real hook (nodes), then this gate unchanged on it and CT7's `leaxer run` graphs; pinned-memory release (workers).

**Honest gaps**: FLUX ControlNets with `region` (tiles, detailer crops), hires passes and masks were not rendered (the code paths are
shared with SDXL and the mask is applied on the token grid, untested in a render); `fp16` / `fp32` FLUX ControlNet dtypes not rendered;
no emulated smaller cards for FLUX; schnell not run; the VAE-decode allocator retries (45 warnings, no failure) remain; the mode-embedder
path is proven to run, not to steer a picture.

## CT5 — IP-Adapter for SDXL (2026-12-12)

**Built** (`python/plugins/leaxer-control`; lane/control already contained lane/nodes, lane/nodes-image and lane/core; lane/nodes is
still at e9d83b0 without the section 8 hook, so the gate runs on `seam_shim`, which now also registers `ip_adapter`):

- `loaders/clip_vision.py`: header-only detection (`vision_model...q_proj` + `visual_projection`, subtype by width), config from the
  sibling `config.json` (vision or full CLIP config) when its shapes fit, else from the shapes plus the head count / activation of the
  known releases; `CLIPVisionModelWithProjection` built on meta and assigned from safetensors (text tower of full CLIP files skipped,
  SDPA attention). Loader `leaxer_control.clip_vision`.
- `loaders/ipadapter.py`: detection of `sdxl_base`, `sdxl_plus` (plus and plus-face) and `flux_xlabs` (refused until CT6); one file =
  two descriptors / entries: the image projection (`leaxer_control.ip_adapter_proj`) and the per-layer `to_k_ip` / `to_v_ip`
  (`leaxer_control.ip_adapter_layers`, an `IpLayers` ModuleList in the release's layer order so sequential offload moves one layer at
  a time). `ipadapter/projection.py`: `ImageProj` and the `Resampler` in the release key layout, sizes from the shapes.
- `ipadapter/reference.py`: crop center / pad / stretch to the encoder's `image_size` (long side truncated as the reference CLIP
  processor does), CLIP normalisation, encode (image embeds or penultimate hidden states), uncond (zero input / zero embeds, optional
  fixed-seed noise), `image_weights` parsing, `concat` / `average` / `norm_average`.
- `ipadapter/records.py` (`ip_adapter` extras per contract 5.4), `ipadapter/weights.py` (block identities from processor names, all
  13 weight types), `ipadapter/attention.py` (`IpRun` per-call plan: adapter slots per row, per-layer weights, sigma window, masks cut
  to the region and resized per token grid; `IpProcessor` wraps each `attn2` processor; `install` / `restore`), `ipadapter/extension.py`
  (the `ip_adapter` factory and extension: entries, install with a fit check, kwargs = plan, restore always), `ipadapter/node.py`
  (`control/ApplyIPAdapter`, ports exactly as contract 4.3).
- `tools/gate_ct5.py` + `tools/gate_ct5_diff.py`: the gate (sections base, sweep, types, kinds, face, multi, mask, control, window, modes,
  refuse, leak, diff). Run from the plugin folder: `flock "$LEAXER_GPU_LOCK" .venv/bin/python -m leaxer_control.tools.gate_ct5 --ckpt
  <sdxl.safetensors> --encoder <clip-vision-vit-h/model.safetensors> --base <ipadapter-sdxl-base.safetensors> --plus
  <ipadapter-sdxl-plus.safetensors> --face <ipadapter-sdxl-plus-face.safetensors> --canny-cn <controlnet-sdxl-canny.safetensors>
  --photo <photo> --portrait <portrait> --second <second reference> --vit-l <clip-vision-vit-l/model.safetensors> --flux-ip
  <ipadapter-flux.safetensors> --out <dir>`.
- Contract: 4.3 and 8 "as built (CT5)" notes. Manifest regenerated (8 nodes, manifest_hash a05fabca8e98); `cargo build --workspace` passes.

**Evidence** (`$LEAXER_EVIDENCE_DIR/CT5/`; every comparison sheet opened and looked at; the anime-tuned SDXL checkpoint of CT3
(`<sdxl.safetensors>`), 1024x1024, dpmpp_2m / karras 24 steps, cfg 5, seed 20261212; references: the street photo of
CT2-CT4, a portrait photo, and an anime render as the second reference; sampler hook = the gate stand-in, the console says so first):

- `gate-console.log` / `gate_ct5.log`: the whole run with node log lines (adapter, encoder, tokens, window; extension install / restore
  with active calls and layer applications), latent hashes, ms and peak VRAM per node; `host-before.txt`: free RAM and VRAM before.
- `input-photo.png`, `input-portrait.png`, `input-second.png`, `map-canny.png`: the references as loaded and the Canny map.
- `render-plain.png`: baseline (latent cad6e222ad84e4ab).
- `render-plus-w{0,0.5,1}.png`, `sweep.png`: plus on the photo; weight 0 = IDENTICAL to the baseline hash (no extension built); 0.5
  carries the photo's palette, light and street; 1 over-saturates into streaky texture on this checkpoint (see gaps).
- `render-type-{style_transfer,composition,style_and_composition,strong_style_transfer,ease_in,weak_input}.png`, `types.png`: style_transfer
  keeps the girl and takes the photo's blue / yellow / pink palette; composition keeps the plain render's look and changes the layout
  (a deeper street with cars and passers-by); style_and_composition adds a blue vehicle behind her with the photo's palette;
  strong_style_transfer is close to linear without the layout; ease_in and weak_input are milder than linear.
- `render-base-w1.png`, `render-base-w1-pad-noise.png`, `plus-vs-base.png`: base (4 tokens) at weight 1 is clean and lighter in effect
  than plus (16 tokens); pad crop + uncond noise 0.3 changes the picture as expected (log shows both options).
- `render-face-plain.png`, `render-face-w{0.7,1}.png`, `face.png`: plus-face on the portrait: the dark cap, glasses, collar and age of the
  reference appear on the prompt's old woman (anime-styled by the checkpoint); the plain portrait has none of them.
- `render-second-only.png`, `render-multi-{concat,average,norm_average}.png`, `multi.png`: two references (photo + second): concat 32
  tokens (negative 32), average and norm_average 16; the mixes take the street from the photo and the red outfit / palette from the
  second; norm_average 0.25 / 0.75 leans to the second.
- `render-pair-plain.png`, `render-pair-full.png`, `render-mask-{left,right}.png`, `mask.png`: two-girl prompt, second reference at 1:
  unmasked both girls and the scene turn red; mask left = only the left girl gets the red hair and outfit, the right girl and the
  street stay plain; mask right = the mirror image.
- `render-control-only.png`, `render-ip-second-0.8.png`, `render-control-ip.png`, `control-ip.png`: canny 0.7 (photo) alone keeps the
  bus layout and figures; the adapter alone gives the second reference's red; both together keep the canny layout (bus front, the
  figures) in the reference's red palette and outfits; entries carry one control and one adapter.
- `render-window-{0-0.5,0.5-1}.png`, `window.png`: plus 1 active in 11 of 24 calls (0-0.5) keeps the adapter's layout without the
  streaks; 0.5-1 (13 calls) keeps the plain layout with the reference's colours.
- `render-mode-{model_offload,sequential_offload}.png`: plus 0.5 with every model on the CPU first: both latents IDENTICAL to the gpu
  render (8c524a7eede59b20); sequential 12.1 s / 6.24 GiB peak against 3.2 s / 8.87 GiB.
- Refusals (log): plus adapter with the ViT-L encoder (clip_vision, hidden size 1280 needed), the FLUX adapter file (Unsupported),
  three image_weights for one image.
- `render-plain-after.png`: plain after every adapter render: IDENTICAL to the baseline hash; the UNet holds only its own
  processors (no IpProcessor left).
- Differential (log, `diff` section, against diffusers 0.43, a plugin dependency): projections base exact (0), plus 6.2e-5 max (fp32);
  one layer (`down_blocks.2.attentions.1...attn2`, scale 0.7) fp32 max 5.2e-6, fp16 7.8e-3 against the reference's own fp16 floor
  5.0e-3; whole UNet with all 70 layers, ours vs diffusers' converter-built processors, fp16 max 2.0e-3 against an adapter effect of
  0.89 (layer order confirmed); after restore the UNet output is IDENTICAL; vision loader vs `from_pretrained` exact, with preparation
  vs `CLIPImageProcessor` cosine 0.9995 (embeds), 0.988 (penultimate states), pixel mean diff 3.9e-3 (uint8 rounding).
- `contact-sheet.png`: inputs and every render, labelled. `manifest-check.txt`: build-manifest, check, check-manifest, cargo build.

**Deviations**
- No sampler hook (lane nodes): every render ran through `seam_shim`; nothing ran through `leaxer run`.
- Image attention is added after the layer's own processor (`to_out` without bias) instead of re-implementing the text attention:
  the text path stays bit-identical, results match diffusers within fp16 rounding (above).
- Per-image weights scale each reference's projected tokens (after projection), and `average` / `norm_average` average tokens, not
  encoder embeddings; uncond for plus is the zero encoder input of the reference implementation (normalised space).
- Weight-type numbers (ease formula, x0.2, InstantStyle blocks) follow the public descriptions; no third-party IP-Adapter node code
  was available or used.

**Inbox**: `control.md` had only the K8 note (already in contract section 3). Sent: nodes (CT5: the hook must call every extension's
`kwargs()` before every network call even when it returns `{}`, and `restore()` in `finally`; reference in `seam_shim`).

**Open items**: the real hook (nodes), then this gate unchanged on it; CT6 (FLUX adapter) and CT7 graphs.

**Honest gaps**: plus at weight 1 (linear) over-saturates on this anime-tuned checkpoint; the math matches diffusers, so this is
read as the adapter (trained on SDXL base) meeting a far-tuned model, not checked on an SDXL base checkpoint (none present). The
region path of the mask (tiles, detailer crops) and hires passes with an adapter were not rendered; emulated smaller cards not run;
`weak_output`, `weak_middle`, `strong_middle`, `ease_out`, `ease_in_out`, `reverse_in_out` computed but not rendered; bf16 UNets not run.


## CT6 — IP-Adapter for FLUX.1 (2026-12-12)

**Built** (`python/plugins/leaxer-control`; lane/control was up to date; lane/nodes is still at e9d83b0 without the section 8 hook,
so the gate runs on `seam_shim`):

- `loaders/ipadapter.py`: `flux_xlabs` detection tightened to `double_blocks.0.processor.ip_adapter_double_stream_k_proj.weight` +
  `ip_adapter_proj_model.proj.weight`; the v2 layout verified from the release's shapes: projection = base `ImageProj` (`proj` 768 ->
  16 x 4096, `norm` 4096), 19 double-block k/v projections 4096 -> 3072 with biases, no single-stream tensors (a file with
  `single_blocks.*.processor.*` is refused as `Unsupported`). Same two entries as SDXL (projection runs in the node; layers bf16 load with
  the transformer); `IpLayer` takes an optional bias; layers dtype defaults per family (fp16 SDXL, bf16 FLUX).
- `ipadapter/flux_attention.py`: `FluxIpProcessor` wraps each double block's own processor (text and image attention unchanged) and
  returns `w_block * attn(norm_q(to_q(x)), k_ip, v_ip) * mask` as the block's third attention output, which diffusers'
  `FluxTransformerBlock` adds to the image stream after the feed-forward (the XLabs formula); `check_fit` (19 layers, 3072 / 4096
  widths). diffusers 0.43's `FluxIPAdapterAttnProcessor` has the same math (bit-identical below) but is not used as a class: it keeps
  the adapter weights inside the transformer (they would join the base's placement / offload hooks instead of being their own
  entries), recomputes the joint attention, and has no per-row batching, per-block weights or masks.
- `ipadapter/attention.py`: the per-call plan (`IpRun`) is shared; `attend()` is the family-neutral image attention (SDXL adds
  `to_out`, FLUX returns it as is); per-block weights are now applied in float32 as both references do; `install` takes the processor class.
- `ipadapter/weights.py`: `flux_blocks` (19 double blocks, kind `double`) and `FLUX_WEIGHT_TYPES` (linear, ease_in, ease_out,
  ease_in_out, reverse_in_out; same formulas along the block index). `ipadapter/extension.py`: the factory accepts `flux_xlabs` on
  `flux1*` models (families checked per arch); install dispatches SDXL / FLUX. `ipadapter/node.py`: FLUX path (ViT-L/14
  `image_embeds`, zero-embeds uncond, encoder width check naming the FLUX release, FLUX weight types only).
- `tools/gate_ct6.py` + `tools/gate_ct6_diff.py`: the gate (sections base, sweep, types, multi, mask, control, window, refuse, leak, diff,
  modes, gguf). Run from the plugin folder: `flock "$LEAXER_GPU_LOCK" .venv/bin/python -m leaxer_control.tools.gate_ct6 --dev
  <flux1-dev-fp8.safetensors> --gguf <flux1-dev-Q8_0.gguf> --clip-l <clip_l.safetensors> --t5 <t5xxl-fp8.safetensors> --ae
  <ae.safetensors> --ip <ipadapter-flux.safetensors> --encoder <clip-vision-vit-l/model.safetensors> --vit-h
  <clip-vision-vit-h/model.safetensors> --canny-cn <controlnet-flux-xlabs-canny.safetensors> --style <reference 1> --portrait
  <reference 2> --photo <photo> --out <dir>`.
- Contract: 4.3 and 8 "as built (CT6)" notes (the CT5 sentence about refusing FLUX files removed). Manifest regenerated (8 nodes,
  manifest_hash 13237fce9b98: ApplyIPAdapter descriptions); `cargo xtask check-manifest` ok; `cargo build --workspace` passes.

**Evidence** (`$LEAXER_EVIDENCE_DIR/CT6/`; every sheet and image named here opened and looked at; FLUX dev fp8 file, T5 fp8,
1024x1024, euler / simple 20 steps, guidance 3.5, seed 20261212, no CFG; reference 1 = the anime render of CT2-CT5 (white hair, red
kimono), reference 2 = the portrait photo, the street photo for the canny map; sampler hook = the gate stand-in, the console says so):

- `gate-console.log` / `gate_ct6.log`: the whole run with node log lines (adapter, encoder, tokens, window; install / restore with
  active calls and 19 layer applications per call), latent hashes, ms, median ms per network call, peak VRAM; `host-before.txt`: free RAM / VRAM.
- `input-style.png`, `input-portrait.png`, `input-photo.png`, `map-canny.png`: inputs as loaded and the Canny map.
- `render-plain.png`: baseline (latent 370a5dcc954ac78f, 655 ms per step, 11.64 GiB).
- `render-ip-w{0,0.5,1}.png`, `sweep.png`: weight 0 = IDENTICAL to the baseline hash (no extension built); 0.5 keeps the woman and
  dresses her in a red robe; 1 takes white hair, an anime-like face, a red robe with a gold head ornament (and a fake signature, a
  trait of this adapter). With the adapter: 664-686 ms per step, 13.36 GiB.
- `render-type-{ease_in,ease_out,ease_in_out,reverse_in_out}.png`, `types.png`: all milder than linear 1 (the woman stays, the red
  garment and its pattern vary); ease_in keeps the plain face with a red jacket, ease_out a red floral robe.
- `render-portrait-only.png`, `render-multi-{concat,average,norm_average}.png`, `multi.png`: reference 2 alone gives a dark coat and a
  medal-like pendant; two references: concat 32 tokens, average / norm_average 16; the mixes combine reference 1's red robe with
  reference 2's dark cap and badge (concat strongest, norm_average 0.3 / 0.7 with the least hat).
- `render-pair-plain.png`, `render-pair-full-{1,0.6}.png`, `render-mask-{left,right}-{1,0.6}.png`, `mask.png`: two-women prompt.
  Weight 1 unmasked collapses to one anime woman; masked left vs right give different pictures (left: photographic, pearl hair
  ornaments; right: anime faces) but BOTH women change in every masked render (mean abs diff left / right half: weight 1 left mask
  54.7 / 43.0, right mask 48.8 / 59.1; weight 0.6: 32.6 / 33.7 and 31.5 / 34.6). See gaps.
- `render-bus-plain.png`, `render-control-only.png`, `render-bus-ip.png`, `render-control-ip.png`, `control-ip.png`: XLabs canny 0.7
  (0-0.6) keeps the photo's bus, figures and balconies; the adapter alone turns the man into a white-haired figure in a red jacket;
  both in one run keep the canny layout with a red bus and red ground (entries carry 1 control + 1 adapter; 14.82 GiB, 691 ms per step).
- `render-window-{0-0.5,0.5-1}.png`, `window.png`: 0-0.5 is nearly the 0-1 picture (FLUX fixes the composition early); 0.5-1 is
  nearly the plain render with small changes.
- Refusals (log): the ViT-H encoder (clip_vision, image embedding width 768 needed), weight_type style_transfer on FLUX.
- `render-plain-after.png`: plain after every adapter render: IDENTICAL to the baseline; transformer processors back to
  FluxAttnProcessor only (0 FluxIpProcessor left).
- Differential (log, `diff` section, against diffusers 0.43): projection fp32 exact (0); vision loader vs `from_pretrained` exact, with
  preparation vs `CLIPImageProcessor` cosine 0.99941; one whole double block (random weights, release layer 0, fp32) image and text
  streams exact (0) against an adapter effect of 16; the real transformer (512x512, bf16, all 19 layers) ours vs the reference
  processors exact (0) at linear and at ease_in per-block weights (effect max 0.85, mean 0.089); mask: the block's image attention is
  zero on 480 of the 512 right-half tokens (the other 32 are the boundary column of the resized mask), but one whole transformer call
  changes the left and right halves almost equally (7.1e-2 / 6.7e-2); after restore the output is IDENTICAL.
- Memory modes (log; reference 1 at 0.7, every model on the CPU first; peak VRAM / median ms per step / sampler s / host peak RSS):
  gpu 13.22 GiB / 649 / 14.0 / 16.7 GiB; model_offload 13.22 / 650 / 16.0 / 17.1; sequential_offload 1.74 / 884 / 21.2 / 34.3 GiB
  (17.4 GiB pinned host memory). Latents IDENTICAL in all modes.
- `gguf-render-{plain,ip-w1,control-ip}.png`, `fp8-vs-gguf.png`: Q8_0 base: plain differs from fp8 (12.1/255, a similar picture), the
  adapter pins it closer (6.6/255), adapter + canny 8.0/255; peaks 13.17 / 14.06 / 15.66 GiB; `gguf-render-plain-after.png` IDENTICAL to
  the Q8_0 plain.
- `sdxl-regression/` (CT5 gate `--only sweep,types,refuse,leak` after the refactor): baseline, weight 0 / 0.5 / 1, style_transfer,
  composition, style_and_composition and strong_style_transfer hashes equal CT5's; ease_in and weak_input changed (weights now applied in
  float32: 3.9 and 6.8/255, the same pictures, `ct5-vs-now-ease_in-weak_input.png`); the FLUX file on SDXL conditioning is now refused by
  the arch check; plain after = baseline.
- `contact-sheet.png`: inputs and every render, labelled. `manifest-check.txt`: build-manifest, check, check-manifest, cargo build.

**Deviations**
- No sampler hook (lane nodes): every render ran through `seam_shim`; nothing ran through `run_node` or `leaxer run`.
- diffusers' `FluxIPAdapterAttnProcessor` is matched bit for bit but not used as a class (reasons above).
- No ComfyUI differential: the XLabs IP-Adapter is not in the ComfyUI reference tree (it lives in a separate custom node); diffusers
  is the reference.
- Per-block weights are applied in float32 (both references do); SDXL ease / weak type renders moved by a few /255 (above).
- The first full run's `diff` section ran out of VRAM after the GGUF section (base, a ControlNet and the adapter still resident); the
  section now runs before `modes` / `gguf`, and the evidence is the second full run (all earlier hashes reproduced).

**Inbox**: `control.md` had only the K8 note (already in contract section 3). Sent: nodes (the FLUX adapter relies on diffusers'
`FluxTransformerBlock` adding a third attention output; keep it if the FLUX forward is replaced), integration (the dev environment's
cargo wrapper runs flock on the shell builtin `command`, which flock cannot execute; CT6 built under the build lock with the cargo binary).

**Open items**: the real hook (nodes), then this gate unchanged on it; CT7 graphs (FLUX union + IP-Adapter).

**Honest gaps**: the attention mask does not localise the reference on FLUX: injection is restricted to the masked tokens (checked),
but the joint attention of later blocks spreads the effect over the whole image, so both people change in every masked render; no
remedy implemented (attention-level regional masking would be new design). Region crops (tiles, detailer) and hires passes with the
FLUX adapter not rendered; `crop` pad / stretch and uncond noise only exercised on SDXL (shared code); a negative / CFG row with the
FLUX adapter not rendered (FLUX dev ran without CFG); emulated smaller cards not run; schnell not run.
