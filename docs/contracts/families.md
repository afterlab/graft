# Contract: model families (Python core)

The shared nodes (latent, sampling, LoRA, VAE) look an architecture up instead of naming SDXL or FLUX.1. Each
family registers what they need once, from its own folder; adding a family needs no edit in a shared file.
Short forms: **CN** = `python/plugins/graft-core-nodes/src/graft_core/`.

## 1. Family registry (`CN/family/registry.py`)

`register(FamilySpec)` at import; `find_family(arch)` / `family_for(arch)` walk the dotted ancestors (`flux1.dev` ->
`flux1`); `families()` lists them (built-in first). The first lookup imports the built-in families:
`graft_core.sdxl.family`, `graft_core.flux.family` and every `CN/families/<family>/family.py` (found by folder, so a new
built-in family is one new folder). A pack registers from its own modules (its nodes import them).

| `FamilySpec` field | Meaning |
|---|---|
| `arch`, `title`, `variants` | root id, display title, child id -> title |
| `latent` | `LatentLayout` (or arch -> layout): `kind` image / video / audio / av, `channels`, `spatial` (pixels per cell), `temporal`, `frames_rule` (`4n+1`), `pixel_multiple` (16 for 2x2-packed DiTs), `audio_rate`, `sample_rate`, `parts` |
| `sampling` | arch -> `SamplingDefaults` (kind, prediction, ztsnr, shift, guidance_embed, steps, cfg, sampler, scheduler, cfg_mode, per_part, experts, output_heads): what a descriptor without a `sampling` block samples with |
| `adapter` | `(module, device, descriptor) -> NetworkAdapter`: one network call on a batch of entries (`sampling/models.py`) |
| `inspect`, `load_network` | header-only file facts; descriptor -> module (the `@g.model_loader` target) |
| `text` | `TextSlot`s: LoRA namespace, runtime, registry subtype, options |
| `vae` | VAE id in the VAE registry (§3) |
| `lora`, `lora_component` | `(arch, base file) -> {"model": index}`, `(arch, None)` -> text tower indexes; the live module name LoRA targets |
| `preview`, `patch_points`, `tiny`, `rules` | preview matrices file, hook points the network calls (§5), tiny writer, the family's header rules |

Arch ids, header rules, downloads and category labels are declared with the SDK (`g.arch_spec`, `g.model_rule`,
`g.declare_model`, `g.category_label`, python-sdk.md §1a); the FamilySpec is the Python side only.

**Behaviour today:** sdxl (4 channels, /8, multiple 8, eps, UNet adapter, KL VAE) and flux1 (16 channels, /8,
multiple 16, dynamic shift 0.5 / 1.15 with guidance, schnell unshifted without guidance) point at the functions
that existed before the registry; SDXL and FLUX.1 outputs are unchanged bit for bit. An arch without a family is
refused by the sampler (`Unsupported`) and samples as discrete eps where only `SamplingSpec.of` is asked.

Descriptor keys (node-catalog.md §4.3): `DESCRIPTOR_KEYS` in `CN/family/descriptor.py`, with the shared helpers
`component`, `handle`, `derive`, `file_identity`.

## 2. Latent helpers (`CN/family/latent.py`)

`shape_for(layout, batch, width, height, frames, seconds)` -> `[B,C,h,w]` / `[B,C,T,h,w]` / `[B,C,L]`; `shapes_for` one
per part of an av layout; `frames_to_latents` / `latents_to_frames` (an `an+b` rule maps `a*n+b` frames to `n+1`),
`seconds_to_latents` / `latents_to_seconds`.

## 3. VAE registry (`CN/components/vae/registry.py`)

`register_vae(id, detect=, load=, encode=, decode=, layout=)`. `LoadVAE` asks every registered `detect(shapes)` (VAE
prefix stripped) for descriptor fields; the first match wins and its `load` id rebuilds the module. `VAEEncode` /
`VAEDecode` call the `encode` / `decode` of the descriptor's `"vae"` (default `"kl"`, the SD / FLUX KL autoencoder).
Every module in `CN/components/vae/` is imported with the registry, so a new VAE is one new file there; the specific VAEs
detect before the KL autoencoder, which claims any LDM-layout file. `flux2` (`components/vae/flux2.py`) is the FLUX.2 VAE:
32 channels, 2x2-patchified and batch-norm normalised to the DiT's 128-channel `[B, 128, H/16, W/16]` latent, the small
decoder variant included, LDM and diffusers key layouts. The pack `graft.flux2` declares its header rules; `examples/scan
--plugins <plugin folder>...` applies a plugin's rules (the scan harness `tiny/sparse.py` passes the family's plugin).

## 4. Quantised weights and text runtime (interfaces)

- `CN/components/quant`: `FORMATS`, `QuantSpec`, `QuantWeight` (plain buffers, never a tensor subclass),
  `QuantLinear` / `QuantEmbedding` / `QuantExperts`, `detect_scheme(header, meta)`, `read_quant_state`, `load_quantized`,
  `register_format`. `read_quant_state` returns each quantised layer as one `QuantWeight` under `P.weight` (int8 and
  ConvRot int8, scaled fp8 new-style and legacy, w3a8–w6a8, nvfp4 with AWQ, mxfp8, ConvRot W4A4; GGUF stays GGUF);
  `load_quantized` turns linears into `QuantLinear` and embeddings into `QuantEmbedding`. An unknown format or a
  stray quant tensor raises `UnsupportedFormat` naming the tensors; svdq_int4 (nunchaku) is detected but needs its
  adapter. Writers: `quantize_fp8_scaled`, `stochastic_downcast` (seeded). LoRA never merges a `QuantWeight`.
- `CN/text/spec.py`: `EncoderSpec`, `TapSpec`, `Recipe`, `RenderedPrompt`, `TextOutput`; `CN/text/generate.py` (`load_llm`,
  `generate`) raises `NotReady` until LLM generation lands.

### Text encoders (decoder-LLM runtime, `CN/text`)

- **API** (`api.py`, frozen: additions only, SM9): `load(spec, path, device, storage)` builds a Qwen3 / Qwen3-VL /
  Qwen2.5-VL / Qwen3.5 encoder from one file with transformers' text-model class (sizes from the header, the rest
  from `configs/<family>/config.json`), filled through `components.quant`; `spec.max_tap` (0-based layer) builds only
  `max_tap + 1` layers; `lm_head`, the vision tower and Qwen3.5's MTP head are never loaded. `encode(module, recipe,
  prompts, images=None) -> TextOutput`; `encode_with(ctx, clip, recipe, prompts)` for a LoadTextEncoder handle
  inside a node (device policy, model manager, patches); `inspect(path) -> EncoderInfo` (family, layout, layers, hidden,
  vocab, heads, storage, quant, final norm present, vision, subtype).
- **Layouts** read: `model.layers.*` (HF), `model.language_model.*` + `model.visual.*`, `model.layers.*` + `visual.*` /
  `model.visual.*`, no prefix, any prefix before `embed_tokens`. A file without the final norm (MiniMax H3's 50-layer
  export) gets an identity norm; metadata `minimax_h3_te` is read into `EncoderInfo.meta`.
- **Taps**: `TapSpec.layers` index transformers' `hidden_states` of the full model (0 embeddings, i = output of layer
  i - 1, the layer count = final norm; negatives from the end); `prenorm_last` takes the last one before the norm;
  `combine` single `[B, L, D]` / stack `[B, K, L, D]` / concat `[B, L, K*D]`. Read with hooks; the forward stops after
  the deepest tap.
- **Recipe** fields (`spec.Recipe`): `padding` none | right | left | multiple_of:N | middle, `max_length` (truncation
  and fixed padding), `positions` default | cumulative_valid | pad_is_1 (explicit 3-axis positions through
  `RenderedPrompt.extras["position_ids"]`), `batch_policy` (prompts share a batch only with fixed-length padding and no
  linear-attention layers, so batching never changes a result), `drop_prefix` (int or `system` = the rendered
  `extras["prefix"]`), `post` masked_list | trim_zero_pad | keep_pads | times_mask, `outputs` embeds (+ ids, taps).
  Prompt weight markup is stripped before rendering. Family lanes own their recipes (SM8), register them with
  `registry.register_recipe` and name them in `TextSlot.options["recipe"]`; `recipe.chat(tokenizer, system=,
  enable_thinking=)` applies the release's own chat template, `recipe.template("...{}...")` a fixed format string.
- **Tokenizers** (`tokenize.tokenizer(name)`): `qwen3`, `qwen3_vl`, `qwen2_5_vl`, `qwen3_5`, `umt5`, vendored, each
  checked against golden ids of the release's tokenizer; Gemma / T5Gemma / H3 tokenizers come from the user's files
  (`tokenize.from_files`).
- **LoadTextEncoder**`(file, family, mmproj?, storage, device auto|gpu|stream|cpu, vision auto|off) -> Clip<A>` with
  `A := from_input(family)`; `family` lists the families with a `decoder_llm` text slot; the file's subtype
  (`qwen3_4b`, `qwen3vl_8b`, `qwen25vl_7b`, `qwen35_9b`, `qwen3vl_32b_h3`, ...; plugin header rules give the registry
  the same subtypes) picks the slot; the slot's recipe decides the layers built. Descriptor: `slot`, `encoder`,
  `subtype`, `layers`, `storage`, `device` (stream = sequential offload).

## 5. Shared call sites (seam SM17)

- `CN/components/attention.attention(q, k, v, *, mask, causal, scale, layout)`: every network's attention; its one
  backend is `F.scaled_dot_product_attention` (bit-identical to calling it directly); `hf_impl()` is the transformers
  `attn_implementation`.
- `CN/patches`: `point(name, hidden, ctx)` at the family's `patch_points` and `run_blocks(name, hidden, ctx, blocks)`
  around the block loop (`hidden` may be a tuple); both are no-ops until `attach(name, patch)` / `set_runner(name, fn)`,
  so the plain loop's output is unchanged.

## 6. Sampling: shifts, references and hooks (`CN/sampling`, `CN/conditioning/references.py`)

- **Latents of any rank.** The layout's kind fixes the rank the Sampler takes (`[B,C,h,w]` image, `[B,C,T,h,w]` video,
  `[B,C,L]` audio); masks of any rank are resized by `CN/latent/masks.mask_for`. A latent with `parts` (joint
  audio-video) is handed to `graft_core.sampling.state.sample_parts`: one ModelSampling and sigma schedule per part (the
  descriptor's `sampling.per_part.<name>`, the family's `SamplingDefaults.per_part`), a shared step index, one network call
  per step with `x_in` / `t` as `PartState`s (returns a dict per part), per-part denoise (node `AVPartSampling`) and noise
  masks (`LatentValue.part_masks`; a part at denoise 0 or mask 0 is given clean at model time 0 and kept); part k > 0
  draws its noise from `state.part_seed(seed, k)`. Nodes: `SplitAVLatent`, `JoinAVLatent`, `EmptyAVLatent` (`CN/latent/av`). The sampled latent comes back on the CPU.
- **Flow shift modes** (`SamplingDefaults.shift` or a descriptor's `sampling.shift`): `none`, `fixed{mu}`,
  `dynamic{base_shift, max_shift, base_seq, max_seq, terminal}` (mu linear in `family.latent.token_count`),
  `empirical{fn: flux2}`, `shift{shift}` (Wan / SD3 sigma shift), `sigmas{list}` (a saved schedule that replaces the
  scheduler's), `logit_normal{mu, std}`. `SetFlowShift` writes `dynamic`, `fixed` or `shift` for any flow family.
- **Batching entries.** An adapter may set `batch_tokens = "repeat"` (unmasked cross-attention: different CLIP lengths
  are tiled to their least common multiple, at most 4x the longest) or `"pad"` (LLM sequences padded, the mask from
  `models.context_of`, an entry's own mask in `extras["attention_mask"]`), and `per_token_time = True` with
  `token_patch` to take `t [n*B, N]` (inpaint: kept tokens at t = 0). `FamilySpec.activation(shape, rows, descriptor)`
  bytes: the CFG batch (4) is halved until 1.5x the estimate fits free VRAM.
- **Hooks.** `extensions.register_hook(id, factory)` + `extensions.with_hook(descriptor, id, **params)` put a hook on a
  model (`sampler_hooks`); hooks and conditioning extensions may define `sigmas(sigmas, ms)` (post-process the schedule)
  and `model_call(call, x_in, t, sigma, rows, extra)` (wrap the per-step network call). The Sampler's optional
  `sigmas: List<Float>` input replaces the scheduler's schedule.
- **References (SM3).** `references.add(cond, latent, desc=, src_bbox=, tgt_bbox=)` (node `ReferenceLatent`) appends to
  `extras["references"]` (JSON) with the latent in `extras["reference.<n>"]`; families read `references.of(entry)` /
  `latents(entries, b)`, place tokens with `sequence(refs, pack, ids, scheme)` and `offsets(scheme, n)` (`kontext` 1,
  `index` i+1, `flux2` 10+10i, `qwen` frame i+1), and read layouts with `layout(refs)` (`{id, desc, src_bbox, tgt_bbox}`).

## 6a. Video pipeline (`CN/video`)

- **Frame counts.** `video.frames` reads both rule forms, `an+b` (Wan, Hunyuan `4n+1`, LTX `8n+1`) and
  `an+b->cn+d` (H3 `17n+5->5n+2`): `valid_frames(layout, n, down|up|nearest)`, `latent_frames`, `pixel_frames`,
  `valid_latents`, `latent_index(layout, frame)` and `frames_for_seconds`. Node `VideoLength`.
- **Video values.** `VideoFromFrames(images, fps, audio?)`, `VideoFrames(video) -> images, fps, frame_count, audio,
  has_audio` (silence when the clip has none), `ResampleFps` (drop / repeat, duration kept). Audio is fitted to the
  frames by sample count, `round(frames * rate / fps)` at its own rate (`nodes.fit_audio`); graft.media saves it.
- **Video VAE nodes.** `VAEEncodeVideo` / `VAEDecodeVideo` pass `[1, 3, F, H, W]` to the VAE registry's
  `encode` / `decode` (frames cut to the VAE layout's rule, sides to its multiple; the latent keeps the clip's fps).
  `memory_mode` and `chunk` (latent frames per time chunk) are passed to VAEs whose functions take them.
  `tiling.temporal_run(fn, total, tile=, overlap=, span_frames=)` is the overlapping temporal tile runner for VAEs that
  carry no state between chunks (outputs blended along time); causal VAEs use `causal_chunks` / `causal_run`.
- **Frame guides.** `FrameGuide` builds `Opaque<graft.core.frame_guides>` (`guides.FrameGuides`: media, frame index,
  negative from the end, strength, role keyframe | reference | control). A family maps them with
  `guides.register_guide_mapper(family, fn(mapped, layout, frames, **kw))`; `map_guides(arch, guides, frames)` resolves
  indexes to `MappedGuide` (pixel frame, latent frame, latent frames covered) and returns the family's result, else a
  `GuideMap`.
- **Context windows.** Node `ContextWindows` adds the sampler hook `context_windows` (window and overlap in pixel
  frames, uniform or looped, pyramid / linear / flat fuse, optional causal anchor). Per window the hook slices the
  latent, per-token time, 5-D extras whose third dim is the latent's frame count, and any extras value with a
  `window(indices)` method; the weighted sum lives on the CPU and returns to the device once per call.
- **Chained segments.** `segments.plan_segments(total, length, carry, layout)`, `register_segment_hook(id, factory)`
  and `run_segments(plan, hook, blend=)`: a family's generator gets each segment and the previous segment's last
  `carry` frames; the driver stitches (carried frames dropped or cross-faded).

## 7. Checks (`graft_core_dev`, dev only)

`python -m graft_core_dev.check_family <family>` (docs/porting-a-model.md §11): tiny writers (safetensors, fp8, GGUF
Q8_0, kohya / PEFT LoRA), chains through the worker's code path (finite, shapes, same seed -> same hash, LoRA 0 = none),
one `run_node` worker-process run, the registry scan of the tiny files and of sparse files made from captured headers,
dry loads, every `dev/**/checks/*.py`, and `graft validate` on the family's examples.
`python -m graft_core_dev.text_check [encoder files...]`: the text runtime's CPU check (tokenizer golden ids and chat
templates, tiny encoders of every family in every layout and fp8 against a plain transformers forward bit for bit,
truncation, pre-norm, batching, post modes, LoadTextEncoder in-process, dry loads of the given headers).
`python -m graft_core_dev.tiny.legacy --save|--compare` hashes tiny SDXL and FLUX.1 chains (EmptyLatent, Sampler,
SamplerAdvanced, LatentUpscale, VAE encode / decode, inpaint) for changes that must keep those outputs identical.
