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

Sections CT1 to CT3 (with both CT3 gap passes) are in [control-ct1-ct3.md](control-ct1-ct3.md).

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
FLUX adapter not rendered (FLUX dev ran without CFG); emulated smaller cards not run; schnell not run. (The mask gap is closed in CT6b.)

## CT6b — FLUX IP-Adapter mask confined to its region; lane notes split (2026-12-12)

Review gaps of CT6 closed: (1) on FLUX the attention mask did not localise the reference (both women changed in every masked
render; injection masking only bounds where the image attention is added, the joint attention of later blocks spreads it);
(2) these notes had grown past 700 lines.

**Built** (`python/plugins/leaxer-control`):

- `ipadapter/flux_regional.py` (new): `RegionalComposite`, forward pre-hook + hook on the FLUX transformer. A network call with
  masked adapter slots runs one pass per masked slot on the sampler's latent (unmasked slots + that slot, injection masked as
  before), plus one adapter-free context pass whose input is the sampler's latent outside the masks and a per-row shadow latent
  inside them; the shadow starts as the sampler's latent and follows the context prediction by an Euler step in sigma from call
  to call (rectified flow, `dx/dsigma = v`). Composite on the packed tokens: `v = (1 - U) * v_ctx + sum_k U * m_k / sum_j m_j * v_k`.
  Outside the masks the prediction comes from a picture that never saw the reference; inside, the reference applies with the rest
  as context. A call without masked slots runs once, unchanged; SDXL is untouched.
- `ipadapter/attention.py`: `IpRun.plan` keeps the call's sigma, rows and batch size for the composite. `ipadapter/extension.py`:
  the FLUX install adds the hooks (processors restored if that fails), `restore` removes them and logs the extra passes.
  `ipadapter/flux_attention.py`: docstring points to the composite.
- `tools/gate_ct6.py`: the mask section renders left / right masks at weight 1 and 0.6 and two masked adapters in one run
  (reference 1 left, reference 2 right), with per-half mean abs diffs; the leak section also counts composite hooks left on the
  transformer. `tools/gate_ct6_diff.py`: the mask check adds one transformer call with the composite.
- Contract 8: "as built, CT6b" note replaces the CT6 limitation. Manifest regenerated (code hash only; manifest_hash 13237fce9b98).
- Lane notes: CT1 to CT3 (both CT3 gap passes) moved unchanged to [control-ct1-ct3.md](control-ct1-ct3.md); this file 323 lines
  before this section.

**Evidence** (`$LEAXER_EVIDENCE_DIR/CT6b/`; gate `--only mask,leak,diff` with the CT6 arguments and inputs: FLUX dev fp8 file, T5 fp8,
1024x1024, euler / simple 20 steps, guidance 3.5, seed 20261212, sampler hook = the gate stand-in; every image named here opened
and looked at):

- `gate-console.log` / `gate_ct6.log`: the run. Plain baseline 370a5dcc954ac78f, pair plain 2f0362a40c0d51e5, pair unmasked at 1 /
  0.6 af35bc12ccc55b96 / b1520e560c6ff4f4: all equal to CT6's hashes (unmasked path unchanged). Masked renders: 20 extra passes
  per render (1293 ms per call against 651 unmasked), peak VRAM 13.37 GiB as without a mask; two masked adapters: 40 extra passes.
- `mask.png` (+ `render-pair-plain.png`, `render-pair-full-{1,0.6}.png`, `render-mask-{left,right}-{1,0.6}.png`): only the masked
  woman changes. Left mask: the left woman gets a red coat (at 1 also a red maple tree behind her), the right woman keeps the
  plain render's tan coat, face and pose; right mask: the right woman gets a red robe (at 1 a bun, a red hair ornament, an
  embroidered badge), the left woman stays the plain render's woman in the rust coat. Mean abs diff vs plain (left / right half,
  /255): weight 1 left mask 44.5 / 5.8, right mask 2.5 / 52.7; weight 0.6 left mask 16.6 / 5.2, right mask 2.5 / 20.0 (CT6:
  54.7 / 43.0, 48.8 / 59.1, 32.6 / 33.7, 31.5 / 34.6). The residual on the unmasked half is faint outlines of the unmasked woman
  (small shifts, visible only in the x3 map), strongest next to the centre line where the soft mask edge lies.
- `mask-diff-before-after.png`: CT6 masked renders against these, each with a |render - plain| x3 map: CT6 maps are bright over
  the whole frame, CT6b maps are bright only on the masked half (made from the saved PNGs by a scratch script).
- `render-mask-two.png` (in `mask.png`): reference 1 on the left, reference 2 on the right: the left woman in a red jacket with
  gold embroidery, the right one in a dark high-collar coat with a small pendant; the whole frame is masked, so the composition
  differs from plain as expected.
- Leak (log): processors back to FluxAttnProcessor only, composite hooks left 0 (root hooks 0), plain after = baseline hash.
- Differential (log): one call with a left mask, injection only: change left / right 7.1e-2 / 6.7e-2; with the composite:
  7.1e-2 / 5.2e-4, 480 of 512 right-half tokens exactly equal to plain (the other 32: the mask's resized boundary column); the
  CT6 parts unchanged (projection, vision, block and whole transformer exact against diffusers); after restore IDENTICAL.
- `manifest-check.txt`: build-manifest, check, check-manifest, `cargo build --workspace` (exit 0). `host-before.txt`: free RAM / VRAM.

**Deviations**
- The remedy is a composite of transformer predictions per region, not a change inside the attention: masking the joint
  attention itself would also change the unmasked region (it would stop seeing the other half). Cost: one extra transformer pass
  per masked slot and call (about 2x the time of a masked render with one slot; no extra VRAM measured).
- The shadow follows an Euler step: exact for euler without CFG (the gate's setting); with other samplers or CFG the region
  outside the mask stays reference-free but drifts by the sampler's difference to an Euler step. Rows that the sampler puts in
  another batch chunk than the masked rows (more than 4 entries, or unequal shapes) are not composited.

**Inbox**: `control.md` had only the K8 note (handled earlier). Sent: none. Not re-sent: the cargo wrapper note to integration
(CT6 sent it; this package again ran cargo under the build lock with the cargo binary).

**Honest gaps**: masks rendered only as hard halves (no feathered mask, no region crop or tile with a masked FLUX adapter); the
composite not rendered with CFG / a negative row, with a non-Euler sampler, with a ControlNet in the same run, in the offload modes
or on the GGUF base; the earlier CT6 sections (sweep, types, multi, control, window, modes, gguf) were not re-run (unmasked calls
take the same path, confirmed by the unchanged unmasked hashes above).

## CT7 — control integration: example graphs, engine runs, emulated cards (2026-12-12)

**Built** (`python/plugins/leaxer-control`, contract §4.6 and §12):

- `examples/`: `sdxl-canny-depth-hires-face`, `sdxl-ip-adapter-control`, `flux-union-ip-adapter-offload` (placeholder model names,
  interface inputs for seed, strengths / weights and (SDXL) the prompt, `PreviewImage` on every control map).
- `tools/engine_shim.py`: the §8 stand-in inside a real worker for engine runs (started by a `sitecustomize` outside the repository);
  a failed sampler call that the host retries gets the same face crop again; `CT7_VRAM_CAP_MB` caps the PyTorch allocator so the
  emulated cards are hard limits; the log names the error of a failed attempt and the PyTorch peak of each attempt.
- `uv.lock` re-resolved with the core pack's versions so `leaxer.control` shares the core environment and worker (contract §12).
- Contract: §4.6 node catalog as built (sections, devices, declared models, defaults and advanced flags from the manifest), §9 row
  for the stand-in, §12 engine runs, emulated cards and the peak table. Plan row CT7: evidence list as run.

**Evidence** (`$LEAXER_EVIDENCE_DIR/CT7/final/`; inputs: a portrait photo, a street photo with a bus, an anime-style
render as the IP-Adapter reference; SDXL runs on an epsilon-prediction checkpoint; every image named here opened and looked at):

- `check-graph.txt`: `cargo xtask check-graph` on each example, exit 0. `validate.txt`: `leaxer validate` on each example (only
  model.missing warnings for the placeholder names) and on a wrong-family copy of the IP-Adapter graph (FLUX ControlNet and
  IP-Adapter files on SDXL conditioning): four `type.arch` errors, exit 2; the same graph with SDXL files: no diagnostics.
  `run-wrong-family.txt`: `leaxer run` refuses it before a worker starts ("graph is invalid", exit 2).
- `model-scan.txt`: `leaxer models list --json` for the new kinds: controlnet sdxl / sdxl_union / flux_xlabs / flux_diffusers,
  ipadapter sdxl_base / sdxl_plus / flux_xlabs, clip_vision vit_h / vit_l, annotator depth_anything_v2 / dwpose_det / dwpose_pose /
  hed, each with its rule; the two standard line-art pickles have no subtype (names say neither, as §3 specifies).
- `<example>-<cap>.console.log` (`leaxer run --headless --cache off` transcript), `.hook.log`, `.samples` (worker VRAM / RSS / free
  RAM every 0.5 s), `.png` (output), `.mapN.png` (control maps) for canny / ip / flux at cap8 / cap12 / cap16 / real: all 12 exit 0.
  `vram-table.md`: the peak table with the error of each failed first attempt. `caps-diff.txt`, `sheet-{canny,ip,flux}.png`: outputs
  per cap side by side with the maps.
- What the pictures show: canny + depth + hires + face: an elderly woman in a white naval uniform with a peaked cap and round
  glasses, smiling, the flag's stars on the left as in the photo; pose, cap, glasses, name tag and ribbon bar follow the canny map,
  the head volume follows the depth map; `canny-real-facecrop.png`: the detailed face region (632x632 crop, hook log "sampler
  region 632x632+299+260 of 1152x1440", both control hints built for the crop) with no visible seam. IP-Adapter + ControlNet: the
  street layout (bus, two standing figures, a walker cut by the right edge, balconies) with two anime women in red kimonos,
  cherry blossoms and a pink / purple palette from the reference; strongly stylised and saturated, the cobblestones harsh where the
  canny map is dense. FLUX union + IP-Adapter: the same street as a clean illustration, blue-and-white bus, the left man in a red
  jacket and red shoes and red foliage from the reference; the prompt's woman in a kimono does not appear (the map's figures win at
  strength 0.6 until 65 %).
- Peak PyTorch allocation of the completed sampler attempts (8 / 12 / 16 GB / no cap): canny-depth-hires-face 4.9 / 11.5 / 12.3 /
  12.3 GiB, IP-Adapter + ControlNet 4.7 / 11.0 / 11.0 / 11.0 GiB, FLUX (sequential offload) 2.6 / 7.4 / 7.4 / 7.4 GiB. Retries: at 8 GB
  each SDXL sampler call fails once (two ControlNets: the second does not fit beside the UNet and the first, "every resident model is
  in use"; IP-Adapter graph: allocator limit), at 12 GB the hires call; the host's retry at `model_offload` passes. Outputs equal to
  the uncapped run within 2/255 (SDXL); FLUX at 8 GB 1.65/255 mean, same picture.
- `budgetonly-canny-cap8.*`: the 8 GB run with `vram_budget_mb` alone: 14.7 GiB of real VRAM used (the budget does not limit
  activations), which is why the hard cap was added. `pass1-cached/`: a first pass without `--cache off`; most runs were served
  from the engine cache and say nothing about memory (kept, not used).

**Deviations**
- The emulated cards are the worker budget plus a PyTorch allocator cap set from the stand-in (CUDA context not counted), not a
  setting of the product; the product's budget alone does not stop activations from using the whole card (see above).
- The face crop reaches the sampler through the stand-in (size match of the next sampler call), not the `region` input, which
  lane nodes adds with the real hook.

**Inbox**: `control.md` holds only the K8 note (handled before CT7). Sent to integration: the build wrapper's `_buildslot` hands
`command cargo` to `systemd-run`, which cannot execute `command` ("Failed to find executable command"); builds and xtask runs here
went through `_buildslot /usr/bin/cargo ...` (still the build slots and memory cap). The earlier CT7 note about another session's
worker holding VRAM is resolved for these runs (the card was free when they ran).

**Honest gaps**: the stand-in hook is still the one that runs (integration package X2 replaces it with the real sampler hook and the
`region` input, then these runs repeat on it); the retries at 8 / 12 GB stay until the model manager plans one call's models together
(workers' joined-entries rule); no TiledUpscale-with-tile-ControlNet example (CT3 rendered it through the harness); available RAM
drops by 26 to 29 GiB during every FLUX run and the 8 GB canny-depth run (20 GiB for the 8 GB IP-Adapter run, 14 GiB at 12 GB;
under 4 GiB otherwise), worker RSS 35 to 47 GiB (mmapped files plus host copies for offload): these runs need about 30 GiB of free
RAM, which matters for the pinned-memory release item of the workers lane.
