# Nodes lane notes, part 2 (N4 to N6)

Continues [nodes.md](nodes.md).

## N4 — SDXL loaders, conditioning, latents (2026-12-12)

**Built** (`python/plugins/graft-core/src/graft_core/`):

- `sdxl/`: `descriptors` (keys, sampling block, sizes, `derive` for descriptor-only changes), `loaders` (registered model
  loaders `graft_core.sdxl_unet`, `sdxl_clip` with both CLIP towers as one `SdxlTextEncoders` entry, `kl_vae`; each reads only its
  own prefixes), `nodes`: LoadCheckpoint (prediction detected from the markers or set; the file is read once, on the first miss, and the
  three entries come out of that read; a second call with resident entries reads nothing), LoadVAE (SD family and the FLUX AE by layout,
  `can_encode` and `latent_channels` in the descriptor, `caps_from`), ClipSetLastLayer (same key, new `last_layer`).
- `conditioning/`: `sdxl_text.py` (moved from `tools/parity/text.py`, now takes the device), `nodes`: TextEncodeSDXL (both encoders on the
  manager's device, size / crop / target time ids, comfy and a1111 weighting, BREAK), ConditioningCombine, ConditioningConcat.
- `latent/nodes.py`: EmptyLatent (SDXL and FLUX presets, custom with the 8 / 16 pixel rule), LatentUpscale (four methods, by factor or to
  size, mask resized), VAEEncode (tiled option, `vae.no_encoder` refusal, crop to the VAE's multiple), VAEDecode (tiled option),
  SetLatentNoiseMask (mask at latent size), LatentBatch (resize to the first, masks kept).
- `loading/vae.py`: `encode`, `decode` with `tile` / `overlap`, and the `tiling` context manager. Tiling sets the attributes the pinned
  diffusers (0.43) has instead of method arguments (`enable_tiling()` takes none) and restores them afterwards.
- Manifest regenerated (29 nodes with the merged lane/nodes-image nodes). `cargo xtask check-manifest` passes. Declared for the compiler (K4):
  `caps_from` on LoadCheckpoint.vae and LoadVAE.vae, `requires: [encoder]` on VAEEncode.vae, `resources.models` on every node with a
  model port, `chain` on the GPU nodes, ComfyUI mappings for the loaders, CLIPTextEncode, EmptyLatentImage, VAEEncode/Decode and
  SetLatentNoiseMask. `tools/nodes_gate.py` is the gate; `NodeHost.run` accepts a list of `(value, type)` pairs for variadic ports.
- lane/nodes-image merged (SaveImage was needed to look at decodes); `pyproject.toml` modules list keeps all entries, manifest regenerated.

**Evidence** (`$GRAFT_EVIDENCE_DIR/N4/`):

- `hires-chain-eps.transcript.txt`, `hires-chain-vpred.transcript.txt`, `hires-{eps,vpred-ztsnr}-{base,final}_00001.png`: the hires-fix chain through
  `python -m graft_worker.run_node --chain` (a real worker process): LoadCheckpoint -> two TextEncodeSDXL -> EmptyLatent 768 -> Sampler 24
  steps -> VAEDecode -> SaveImage, then LatentUpscale x1.5 bicubic -> Sampler denoise 0.5 -> tiled VAEDecode -> SaveImage (768 base, 1152
  final), on the eps checkpoint and the v-pred + zero-terminal-SNR one (log line: prediction v + zero-terminal SNR (detected)). Looked at:
  clean images, the final one keeps the base composition and adds detail.
- `weighting-break.png`, `nodes_gate.log`: one seed and latent: plain, (x:1.0) (latent hash identical to plain), (x:1.5) comfy and a1111,
  [x], ((x)), BREAK (231 tokens = 3 chunks). Weighted prompts change the composition (RMS vs plain 0.81-0.90, BREAK 1.11; comfy vs a1111 0.70).
- `clipskip-eps.png`, `clipskip-vpred-ztsnr.png`: ClipSetLastLayer -2 / -1 / -3, same seed, same weights key. -2 and -3 render normally (a
  different image), **-1 renders colour noise (eps) and a pale texture (v-pred)**: the raw last layer (no final norm, as ComfyUI's SDXL
  clip skip does) is not what the checkpoints were trained on (cross-attn std 2.79 vs 0.78). A variant that applies the final layer norm at -1
  was tried and rendered a pale texture too, so -1 stays the raw last layer (parity); the node description says so.
- `vae-roundtrip-decoders.png`, `vae-flux-ae.png`: VAEEncode then VAEDecode untiled and tiled (PSNR 35.4 / 35.0 dB against the generated
  image; tiled vs untiled decode of one latent 40.0 dB), a decoder-only VAE that still has its encoder (encodes), a synthesised encoder-less one
  (decodes identically, VAEEncode refuses with `vae.no_encoder`), the FLUX AE (arch flux1, 16 channels, round trip 37.9 dB).
- `combine-concat.png`: A, B, Combine(A, B) (2 entries, averaged at sampling), Concat(A, B) (77 + 77 -> 154 tokens).
- `inpaint-mask.png`: SetLatentNoiseMask on the right half; the left half is unchanged in latent space (max |change| 0).
- `check-manifest.txt`: `cargo xtask check-manifest` on the generated manifest.

**Deviations and findings**

- ClipSetLastLayer is declared `Clip<A: sdxl>` (the catalog said `Clip<A>`): FLUX clips have no clip skip.
- Diffusers 0.43 `AutoencoderKL.enable_tiling()` has no parameters, so tiling sets `tile_sample_min_size`, `tile_latent_min_size` and
  `tile_overlap_factor` (catalog row updated). Encoding returns the distribution mean.
- A decoder-only VAE with no encoder keys has its encoder side on the meta device; the model manager's `module.to(device)` fails on it, so the
  `kl_vae` loader sets `encoder` and `quant_conv` to None when the layout has no encoder (`loading.load_vae` itself is unchanged).
- Worker executor: `reset_peak_memory_stats` raises "Invalid device argument" when the very first task of a fresh process runs before any CUDA
  use (a node on the CPU as the first task). `NodeHost` initialises CUDA first; request in the workers inbox.
- `compile_demo --plugins` was not run: lane/core's compile example is not in this branch (N3 ran it from an export). The compiler-facing
  fields are in the manifest as listed above.

**Inbox**: K3 (FLUX AE encoder capability): DONE, LoadVAE derives `can_encode` from the layout (FLUX AE: encoder.* suffices; SD family: encoder.*
and quant_conv.*), the gate prints `can_encode True` for the FLUX AE. K4 manifest fields: DONE for LoadCheckpoint, LoadVAE, VAEEncode, VAEDecode,
TextEncodeSDXL, ClipSetLastLayer; `TextEncodeFlux.max_length` and the FaceDetailer document stay with N6 / N8. W4 loader convention: followed
(registered loaders, `loader`/`key`/`arch`/`name`/`bytes` in every descriptor). From N7: the Vae handle keeps its manager module as a diffusers
`AutoencoderKL` with `can_encode` and `latent_channels` in the descriptor and the model-space latents `(z - shift) * scale`; the shared helpers are
`loading.vae.encode` / `decode` (answer in the nodes-image inbox).

**Open items**: none for N4. Left for later packages: FLUX loaders and TextEncodeFlux (N6), LoRA (N5).

## N5 — LoRA engine and LoadLoRA (2026-12-12)

**Built** (`python/plugins/graft-core/src/graft_core/loras/`, `tools/`):

- `keys`: every key split into namespace (`model`, `te1`, `te2`), module path and one suffix vocabulary for kohya / LyCORIS
  (underscored), diffusers / PEFT and ai-toolkit (`transformer.`, `unet.`, `text_encoder(_2).`), reference names with PEFT suffixes and
  XLabs (`processor.*_lora*`); `classify` names lora (incl. LoCon), locon_tucker, loha, lokr, diff, and reports anything with a tensor
  outside its kind's vocabulary as unsupported (`dora_scale` / PEFT `lora_magnitude_vector` allowed on every kind).
- `adapters`: LoRA / LoCon (`up @ down * alpha / r`, conv), Tucker LoCon (`lora_mid`), LoHa (plain and Tucker `t1/t2`), LoKr (full or
  factorised sides, Tucker `t2`, `alpha / r` only for a factorised side), full diff (+ `diff_b`), DoRA (`m (W + dW) / ||W + dW||`, output or
  input axis by the magnitude's shape, strength `W + s (W' - W)`).
- `targets`: SDXL UNet index through the LDM -> diffusers map traced from the base checkpoint's own key list (N1's `keymap`), CLIP-L / CLIP-G /
  T5 by Hugging Face names (with or without `text_model.`); FLUX: the reference -> diffusers map traced **row by row** from diffusers' public
  transformer converter (each tensor of the base file replaced by a column of row codes), so fused `qkv` -> `to_q/k/v`, `linear1` -> q, k, v,
  `proj_mlp` and the `norm_out` scale/shift swap give exact source rows; XLabs names translate to reference names (single-block `qkv_lora` =
  rows 0..9216 of `linear1`). Index built from meta modules, cached per base file.
- `mapping`: `plan_file` -> placements (module + adapter rows) and `MappingReport` (format, kinds, per-component matches, unmatched,
  unsupported, shape errors, strays). A report that is not ok is never applied; LoadLoRA and the samplers raise with the report.
- `apply`: merge in float32 with a CPU backup per weight (restore = copy back, bit-exact) for plain fp16 / bf16 / fp32 weights; side path
  (forward hook, `up(down(x))` scaled, conv analog; dense delta for LoHa / LoKr / diff / DoRA) for fp8 `CastLinear`, GGUF, NF4 and on request.
  `PatchState` on the root module keyed by the ordered patch signature: same set = nothing to do, longer stack = only the rest, else restore
  then apply.
- `engine.use_model(ctx, handle)`: materialise + `models.use` + bring the module to the descriptor's patch set. Sampler (`sampling/run.py`)
  and TextEncodeSDXL now go through it. Handles keep the base `key` (one manager entry); the descriptor gains `patches`, `patched_key` and
  `lora_role` (node-catalog 4.3 / 4.5 updated).
- `nodes`: LoadLoRA (model, optional clip, lora, strength_model, strength_clip, advanced `apply` auto / side_path). Strength 0 returns the
  input handle unchanged; text-encoder adapters without a clip input are logged as not applied; an SDXL LoRA on FLUX (or any unmatched key)
  fails with the report. Manifest regenerated (30 nodes incl. LoadLoRA, ComfyUI mapping `LoraLoader`).
- `files`: safetensors only (pickle formats refused), parsed files cached (4, by identity) with their plans.
- Tools: `make_lora` (FLUX: one seeded rank-16 delta, RMS 0.2 x the base weight's, written as kohya with `alpha = r/2` and doubled up, XLabs
  and diffusers; SDXL: a kohya file re-expressed exactly as LoHa `(up/u, down/v) * (u v^T)` and LoKr `[[2]] x up @ (down/2)`), `lora_report`
  (rewritten on the engine; SDXL or FLUX base auto-detected), `lora_gate` (evidence below). `tools/parity/lora.py` removed; `sdxl_gate`'s LoCon
  section uses the engine (imports checked; that N1 gate was not re-run, its LoCon path is the engine's merge / restore exercised below).

**Evidence** (`$GRAFT_EVIDENCE_DIR/N5/`; all looked at):

- `sdxl-kohya-sweep.png`, `sdxl-locon-sweep.png`, `sdxl-loha-sweep.png`: v-pred + ztsnr checkpoint, LoadCheckpoint -> LoadLoRA -> TextEncodeSDXL
  -> Sampler (dpmpp_2m / karras, 24 steps) -> VAEDecode, strengths 0 / 0.5 / 1 for a local kohya file with text-encoder adapters, a local
  LyCORIS LoCon (38 3x3 conv adapters) and a synthesised LoHa. Each strength shifts the style progressively; strength 0 equals the unpatched base
  (same latent hash). Log: 722 / 788 merged per patch set, "restored the base" on every switch, no model reload after the first move.
- `sdxl-equivalence.png`: the source kohya, the LoHa and the LoKr re-expressing it, all at 1.0, look the same (per-module deltas equal to 7e-7;
  LoKr latent bit-identical to the kohya one, LoHa latent RMS 0.15 from fp16 rounding flips over 24 steps); the other kohya file at 1.0 on the side
  path next to the same file merged: latent RMS 0.015 (base vs merged 0.82), visually the same.
- `sdxl-model-clip-strengths.png`: base, model 1 / clip 0, model 0 / clip 1, model 1 / clip 1 (latent RMS vs base 0.82, 0.20, 0.82).
- `sdxl-stack.png`: base, LoCon 0.8, kohya 0.8, LoCon 0.8 + kohya 0.8 chained (two patches in order, same base key).
- `lora_gate-sdxl.log`: the above (run twice; the second run, with the trigger tags passed as options, gave the same latent hashes), and the base re-rendered after every patch set: latent identical to the first base render (restore is
  bit-exact).
- `flux-fp8-formats.png`, `flux-gguf-formats.png`, `lora_gate-flux.log`: FLUX dev fp8 and GGUF Q4_K_S, 1024^2, euler / simple 20 steps:
  kohya 0 / 0.5 / 1, XLabs and diffusers at 0.5 and 1, and kohya 0.5 + diffusers 0.5 stacked. Side path on every module (342 / 304
  placements, 0 merged). The three formats give **identical latents** at the same strength on both bases; the stack is within latent RMS
  0.030 (fp8) / 0.020 (GGUF) of one file at 1.0; the sweep is visibly progressive (the fox turns to the camera) with intact image quality.
  `flux-pixel-diffs.txt`: panel-to-panel mean pixel differences (formats 0.00 at equal strength; 0 vs 1 about 10.7 / 255).
- `lora_report-sdxl.txt` (six local SDXL LoRAs + the synthetic LoHa and LoKr on the v-pred base), `lora_report-sdxl-eps.txt` (eps base),
  `lora_report-flux-*.txt` (three formats on dev fp8, dev Q8_0, dev Q4_K_S, schnell fp8): 0 unmatched, 0 unsupported, 0 shape errors, 0 strays,
  exit 0. `lora_report-negative-sdxl-lora-on-flux.txt`: an SDXL LoRA against a FLUX base lists every key as unmatched (exit 1).
- `diff_check.txt` (script `diff_check.py.txt`, run from the scratch dir with the ComfyUI reference imported in-process): merged weights against
  ComfyUI's adapter math for LoRA, LoCon 3x3, Tucker LoCon, LoHa (plain, flat conv, Tucker), LoKr (three forms), full diff, DoRA: 0 or 3.6e-8
  relative; side path forward equal to the merged forward; restore bit-exact. FLUX: our per-module deltas equal diffusers' private kohya / XLabs
  converters exactly (342 / 304 modules).
- `check-manifest.txt`: `cargo xtask check-manifest` on the regenerated manifest. `flux-first-pass/`: an earlier FLUX run with a 4x weaker synthetic
  delta (formats identical too, but the sweep was too subtle to judge by eye), kept for reference.

**Deviations and findings**

- FLUX key mapping is traced from the public transformer converter rather than calling diffusers' private LoRA converters at run time; those
  converters only handle plain LoRA, while the traced map serves every adapter kind in every layout. The private converters are the differential
  reference (identical deltas). Contract text updated.
- Handle `key` stays the base key (manager entry); `patched_key` (sha256 of base key + patches + strengths) is in the descriptor. The contract
  said "patched key = base key + patches"; a different handle key would make the manager load the base a second time.
- DoRA with an output-axis magnitude: ComfyUI takes the norm of the original weight there; we follow LyCORIS / PEFT (norm of W + dW). ComfyUI's
  Tucker LoKr raises inside its own code (`view` on a non-contiguous kron); ours makes the factors contiguous.
- LoHa vs kohya latent RMS 0.15 for deltas equal to 7e-7: fp16 rounding of merged weights flips, amplified by 24 v-pred steps; images agree.

**Inbox**: request to nodes-image: TiledUpscale (`tiled/run.py`) must run its model through `loras.engine.use_model` so LoRA patches apply
there. No open requests for the nodes lane were added for N5.

**Open items**: none for N5. For N6: the FLUX clip entry should expose `clip_l` and `t5` attributes and TextEncodeFlux run through
`use_model`, so `te1` / `te2` adapters of FLUX LoRAs apply (the index for them is built); NF4 weights take the side path (no NF4 base existed
to run in N5).


## N6 - FLUX nodes and memory modes (2026-12-12)

The first N6 attempt was killed by an out-of-memory event with its work uncommitted; reviewed, kept (all of it was sound), completed and committed.

**Built** (`graft_core/flux/`, `loading/memory.py`, `tools/flux_*`):

- Nodes: LoadDiffusionModel (bf16 / fp8 / GGUF, `weight_dtype`, `quantize: nf4`, per-model `memory_mode`), LoadFluxTextEncoders (CLIP-L + T5-XXL as one
  manager entry with towers `clip_l` and `t5`; `t5_dtype`; `device auto|gpu|cpu`), TextEncodeFlux (`max_length` auto / 256 / 512; auto is resolved by the
  compiler from the sampler's model: 512 dev, 256 schnell; runs through `loras.engine.use_model` so FLUX text-encoder LoRA adapters apply; encodings
  cached), FluxGuidance. Manifest regenerated (34 nodes), which also clears the stale-hash request from K6.
- `loading/quant.retype_linears` (`storage=` on the transformer and T5 loaders), `flux/nf4.py` (block linears to bitsandbytes NF4 one layer at a time on
  the accelerator, module returned on the host; descriptor bytes estimate 5.77 GiB vs 5.80 resident), `loading/memory.py` (per-model memory override
  around a use, make_room, encoder placement, pinned-memory release), `NodeHost.set_vram_budget` to emulate smaller cards.
- Gate: `python -m graft_core.tools.flux_nodes_gate --flux-dir <dir> --out <dir> [--only dev,schnell,img2img,inpaint,nf4,memory]`, under the GPU lock;
  `flux_rig` (node-by-node graph with per-stage peak VRAM), `flux_memory` (scenarios; refuses to start a scenario with under 16 GiB of RAM available).
- EmptyLatent FLUX presets, pack/unpack with ids, img2img and SetLatentNoiseMask inpaint were already in the sampler / latent nodes (N3, N4); N6 drives them.

**Evidence** (`$GRAFT_EVIDENCE_DIR/N6/`, all looked at):

- `dev-grid.png`, `dev-fox.png`, `dev-sign.png`, `gate-dev_schnell.log`: dev fp8, 20 steps euler / simple, guidance 3.5; the neon sign reads GRAFT; the
  encode log prints "T5 length 512". `dev-guidance.png`: FluxGuidance 1.5 / 3.5 / 7; the 3.5 image is pixel-identical to TextEncodeFlux at 3.5.
- `schnell-grid.png` (+ singles): schnell, 4 steps, no guidance, "T5 length 256" printed (the manifest resolves auto to 256 for flux1.schnell).
- `img2img.png`: VAEEncode of the dev render, denoise 0.4 / 0.6 / 0.8 with an autumn prompt; mean pixel difference to the source 6.2 / 7.7 / 10.1 of 255,
  growing with denoise (leaves appear from 0.6). `inpaint.png`: SetLatentNoiseMask over the face, sunglasses added; outside the mask 0.34 / 255
  from the VAE round trip, inside 29.9 / 255.
- `nf4-vs-fp8.png`, `gate-nf4.log`, `nf4-lora.png`: same file, seed and prompt, 20 steps. fp8 (file storage): 11.16 GiB resident VRAM, sampler peak 16.44 GiB.
  NF4: **5.80 GiB resident**, peak 11.25 GiB; the image is a different but equally clean fox (latent RMS 0.352, PSNR 21.4 dB between the two). A kohya
  LoRA on the NF4 model through the side path matched all 152 adapters and renders cleanly.
- `memory-modes.png`, `gate-memory.log`: load, encode, 4-step sample at 1024x1024, decode, with the manager planning for the emulated card and torch
  refusing allocations past it (dev at 4 steps is under-denoised on purpose: the figure is peak VRAM, and the images show every successful mode
  gives the same picture). Peak VRAM in GiB (stage maxima: encode / sample / decode):
  - real card, fp8, gpu: 18.51. 16 GiB cap fp8: gpu 13.71, model_offload 11.65, sequential 7.34, auto 13.71.
  - 12 GiB cap fp8: gpu and model_offload fail with out of memory in the sampler (the 11.1 GiB transformer plus activations), sequential 7.34, auto picks sequential 7.34.
  - 8 GiB cap fp8: gpu and model_offload fail; sequential 2.55, auto 2.55 (encoders go to the CPU by themselves), explicit encoders cpu 2.55.
  - 8 GiB cap NF4: gpu 7.47, model_offload 6.29, sequential (runs as model_offload) 6.29, auto 7.47; 12 GiB NF4 gpu with the encoders on the card fails in the decode.
  - 8 GiB cap GGUF Q4_K_S: model_offload 6.99, sequential 1.67 (group offloading works with GGUF parameters: same latent as model_offload), auto fails in the
    decode (auto keeps the whole model on the card with a tenth reserve; the host's one OOM retry, not used by this gate, steps it down).
  - Latents are identical across modes for the same weights and encoder placement (fp8 8 GiB group 426c861f..., fp8 12 / 16 GiB group 80b9b7e1...; the two
    groups differ only because the encoders ran on the CPU at 8 GiB).
- Host RAM: the gate's process peaked near 27 GiB (an 11 GiB fp8 model, pinned copies, encoders) and returned to about 10 GiB between scenarios.

**Findings and deviations**

- diffusers group offloading with streams pins a copy of the whole model (about 11 GiB, shown as Shmem) that torch's host allocator keeps after the model is
  gone: one process reached 32 GiB and this was most likely the earlier out-of-memory event. `release_pinned_memory` (`torch._C._host_emptyCache`) now runs after
  every sequential use and in the gate between scenarios; a request to the workers lane asks the manager to do it on unload.
- bitsandbytes NF4 layers cannot be group offloaded (the quantisation state stays on the host and bnb fails with "invalid argument to getCurrentStream"):
  `resolve_mode` turns sequential offload into model offload for NF4 models, logged.
- The primary NF4 path of the contract (`BitsAndBytesConfig` through the diffusers quantizer) was not used: our replace loop works from any source storage
  (fp8, GGUF, bf16) one layer at a time, so the contract text now describes that.
- The 12 GiB and 8 GiB failures above are real results of the emulation (the manager plans for the cap and torch enforces it); they are what the modes are for.

**Inbox**: handled the K6 manifest request (regenerated). Sent to workers: pinned host memory after group offloading, NF4 and group offloading.

**Open items**: none for N6. H5 reviews the emulated caps on the real card.
