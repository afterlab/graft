# Contract: model families (Python core)

The shared nodes (latent, sampling, LoRA, VAE) look an architecture up instead of naming SDXL or FLUX.1. Each
family registers what they need once, from its own folder; adding a family needs no edit in a shared file.
Short forms: **CN** = `python/plugins/graft-core-nodes/src/graft_core/`.

## 1. Family registry (`CN/family/registry.py`)

The functions in a `FamilySpec`, and those of a VAE (§3), are called as 0.1.0 calls them; a later argument goes by keyword and only to a function that
names it ([the promise](README.md#compatibility-in-01x)).

`register_family(FamilySpec)` at import; `find_family(arch)` / `family_for(arch)` walk the dotted ancestors (`flux1.dev` ->
`flux1`); `families()` lists them (built-in first). The first lookup imports the built-in families:
`graft_core.sdxl.family`, `graft_core.flux.family` and every `CN/families/<family>/family.py` (found by folder, so a new
built-in family is one new folder). A pack registers from its own modules (its nodes import them). The ids of a
plugin's family, VAEs, recipes, hooks, mappers and readers start with its name (plugin-manifest.md §6, "Names"); a name another package has is refused, and the error names both.

Plugins get these functions from `graft_core.toolkit`. **Provisional** there, so that a later 0.1.x may change them: the fields `lora`, `lora_component`, `references`,
`reference_nodes`, `token_extras`, `preview`, `patch_points`, `tiny` and `activation` of `FamilySpec`, hooks and extensions, what reads LoRA files and references (§6), frame guides
and `temporal_run` (§6a). The other fields, the adapter, VAEs and text recipes are promised.

| `FamilySpec` field | Meaning |
|---|---|
| `arch`, `title`, `variants` | root id, display title, child id -> title |
| `latent` | `LatentLayout` (or arch -> layout): `kind` image / video / audio / av, `channels`, `spatial` (pixels per cell), `temporal`, `frames_rule` (`4n+1`), `pixel_multiple` (16 for 2x2-packed DiTs), `fps` (what a video family's clips play at: an empty latent and VAE decode video take it), `audio_rate`, `sample_rate`, `parts` |
| `sampling` | arch -> `SamplingDefaults` (kind, prediction, ztsnr, shift, guidance_embed, steps, cfg, sampler, scheduler, cfg_mode, distilled, per_part, experts, output_heads): what a descriptor without a `sampling` block samples with |
| `adapter` | `(module, device, descriptor) -> NetworkAdapter`: one network call on a batch of entries (`sampling/models.py`) |
| `inspect`, `load_network` | header-only file facts; descriptor -> module (the `@g.model_loader` target) |
| `text` | `TextSlot`s: LoRA namespace, runtime, registry subtype, options |
| `vae` | VAE id in the VAE registry (§3) |
| `lora`, `lora_component` | `(arch, base file) -> {"model": index}`, `(arch, None)` -> text tower indexes; the live module name LoRA targets |
| `references` | whether the network reads what `ReferenceLatent` adds: at False the node says that it does nothing and passes the conditioning on, at None (not said) it warns that it may |
| `reference_nodes` | the family's own nodes for reference pictures: `ReferenceLatent` refuses and names them |
| `token_extras` | extras with one row per text token -> the value of a token without one (None: it adds no rows); `ConditioningConcat` joins them as it joins the tokens |
| `preview`, `patch_points`, `tiny`, `rules` | preview matrices file, hook points the network calls (§5), tiny writer, the family's header rules |

Arch ids, header rules, downloads and category labels are declared with the SDK (`g.arch_spec`, `g.model_rule`,
`g.declare_model`, `g.category_label`, python-sdk.md §1a); the FamilySpec is the Python side only. The `steps`, `cfg`, `sampler` and
`scheduler` of `SamplingDefaults` are what a Sampler fed by the family is set to: each family's `g.arch_spec` carries them as its
`sampling` block (`toolkit.family.fitting(defaults, variants)`, provisional), with the variants one family has (`fitting_variant(name,
values, words=..., pattern=...)`, the words its loader reads in a file name). The app writes them into a Sampler when a model is wired
in (#171); the Sampler's own defaults stay 28 / 6 / euler / normal, so a workflow keeps the values it had.

**Behaviour today:** sdxl (4 channels, /8, multiple 8, eps, UNet adapter, KL VAE) and flux1 (16 channels, /8,
multiple 16, dynamic shift 0.5 / 1.15 with guidance, schnell unshifted without guidance) point at the functions
that existed before the registry; SDXL and FLUX.1 outputs are unchanged bit for bit. An arch without a family is
refused by the sampler (`Unsupported`) and samples as discrete eps where only `SamplingSpec.of` is asked.

Descriptor keys (node-catalog.md §4.3): `DESCRIPTOR_KEYS` in `CN/family/descriptor.py`, with the shared helpers
`component`, `handle`, `derive`, `file_identity`.

## 2. Latent helpers (`CN/family/latent.py`)

`shape_for(layout, batch, width, height, frames, seconds)` -> `[B,C,h,w]` / `[B,C,T,h,w]` / `[B,C,L]`; `shapes_for` one
per part of an av layout; `frames_to_latents` / `latents_to_frames` (they ask `video.frames` (§6a): `an+b` rounds down, `an+b->cn+d` up to whole chunks),
`seconds_to_latents` / `latents_to_seconds`.

## 3. VAE registry (`CN/components/vae/registry.py`)

`register_vae(id, detect=, load=, encode=, decode=, layout=)` (what `encode` and `decode` take: `VaeEncode`, `VaeDecode`). `LoadVAE` asks every registered `detect(shapes)` (VAE
prefix stripped) for descriptor fields; the first match wins and its `load` id rebuilds the module. `VAEEncode` /
`VAEDecode` call the `encode` / `decode` of the descriptor's `"vae"` (default `"kl"`, the SD / FLUX KL autoencoder).
Every module in `CN/components/vae/` is imported with the registry, so a new VAE is one new file there; the specific VAEs
detect before the KL autoencoder, which claims any LDM-layout file. A `decode` that works on one picture of a batch after the other is registered with
`one_at_a_time=True`, and `VAEDecode` then plans the memory of one picture, whatever the batch. `flux2` (`components/vae/flux2.py`) is the FLUX.2 VAE:
32 channels, 2x2-patchified and batch-norm normalised to the DiT's 128-channel `[B, 128, H/16, W/16]` latent, the small
decoder variant included, LDM and diffusers key layouts. The pack `graft.flux2` declares its header rules and registers the FLUX.2 family (`flux2`, variants `flux2.klein4b` / `flux2.klein9b` / `flux2.dev`: 128 channels, /16, empirical shift, decoder-LLM text slots `qwen3_4b` / `qwen3_8b` with recipe `flux2.klein`, references at the `flux2` offsets; docs/families/flux2.md); it also registers FLUX 3 Image Klein (`flux3`, variants `flux3.klein` (flow map, the `flux3.schedule` sampler hook passes the target time) / `flux3.base`: the FLUX.2 VAE latent typed by the node FLUX.2 VAE for FLUX 3, sigma shift 6.93, decoder-LLM text slot `qwen3vl_4b` with recipe `flux3`, references at l = -1, -2, ...; docs/families/flux3.md); `examples/scan
--plugins <plugin folder>...` applies a plugin's rules (the scan harness `tiny/sparse.py` passes the family's plugin).

## 4. Quantised weights and text runtime (interfaces)

- `CN/components/quant`: `FORMATS`, `QuantSpec`, `QuantWeight` (plain buffers, never a tensor subclass),
  `QuantLinear` / `QuantEmbedding` / `QuantExperts`, `detect_scheme(header, meta)`, `read_quant_state`,
  `register_format`; `CN/loading/quant.py` `load_quantized(module, state, …, ignore_unexpected=())` fills a module built without memory with them. `read_quant_state` returns each quantised layer as one `QuantWeight` under `P.weight` (int8 and
  ConvRot int8, scaled fp8 new-style and legacy, w3a8–w6a8, nvfp4 with AWQ, mxfp8, ConvRot W4A4; GGUF stays GGUF);
  `load_quantized` turns linears into `QuantLinear` and embeddings into `QuantEmbedding`. An unknown format or a
  stray quant tensor raises `UnsupportedFormat` naming the tensors. Grouped w*a8 weights are decoded to int8 at load, on the
  card while it has 1 GB free (seconds instead of a minute for a 9B model, the same bytes). svdq_int4 (nunchaku) is detected but needs its
  adapter. Writers: `quantize_fp8_scaled`, `stochastic_downcast` (seeded). LoRA never merges a `QuantWeight`.
- `CN/text/spec.py`: `EncoderSpec`, `TapSpec`, `Recipe`, `RenderedPrompt`, `TextOutput`; `CN/text/generate.py` (`load_llm`,
  `generate`): LLM generation (section "LLM generation" below).

### Text encoders (decoder-LLM runtime, `CN/text`)

- **API** (`api.py`, frozen: additions only): `load(spec, path, device, storage)` builds a Qwen3 / Qwen3-VL /
  Qwen2.5-VL / Qwen3.5 encoder from one file with transformers' text-model class (sizes from the header, the rest
  from `configs/<family>/config.json`), filled through `components.quant`; `spec.max_tap` (0-based layer) builds only
  `max_tap + 1` layers; `lm_head`, the vision tower and Qwen3.5's MTP head are never loaded. `encode(module, recipe,
  prompts, images=None) -> TextOutput`; `encode_with(ctx, clip, recipe, prompts, images=None, videos=None)` for the handle of
  any text encoder inside a node, whichever runtime it loads with (device policy, model manager, patches); `CN/text/loader.py`
  `load_text_encoder(ctx, file, arch=…)` makes that handle; `inspect(path) -> EncoderInfo` (family, layout, layers, hidden,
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
  Prompt weight markup is stripped before rendering. Each family registers its own recipes with
  `registry.register_recipe` and names them in `TextSlot.options["recipe"]`; `recipe.chat(tokenizer, system=,
  enable_thinking=)` applies the release's own chat template, `recipe.template("...{}...")` a fixed format string.
- **Tokenizers** (`tokenize.tokenizer(name)`): `qwen3`, `qwen3_vl`, `qwen2_5_vl`, `qwen3_5`, `umt5`, vendored, each
  checked against golden ids of the release's tokenizer; Gemma / T5Gemma / H3 tokenizers come from the user's files
  (`tokenize.from_files`).
- **LoadTextEncoder**`(file, family, mmproj?, weight_dtype, device auto|gpu|stream|cpu, vision auto|off) -> Clip<A>` with
  `A := from_input(family)`; `family` lists the families with a `decoder_llm` text slot; the file's subtype
  (`qwen3_4b`, `qwen3vl_8b`, `qwen25vl_7b`, `qwen35_9b`, `qwen3vl_32b_h3`, ...; plugin header rules give the registry
  the same subtypes) picks the slot; the slot's recipe decides the layers built. Descriptor: `slot`, `encoder`,
  `subtype`, `layers`, `storage`, `device` (stream = sequential offload), `vision` (auto: a VL file's tower is attached
  on the first picture; off: pictures are refused).
- **GGUF files** (`CN/text/gguf`): GGUF text encoders, LLMs and vision projectors are read in Hugging Face names, so
  every runtime above builds from them unchanged. llama.cpp names are translated per architecture with the converter's
  value transforms undone: `qwen2`, `qwen2vl`, `qwen3`, `qwen3vl` (names only), `qwen35` (norms stored as w + 1,
  `A_log` as -exp, squeezed `conv1d`, tiled value heads, merged `attn_qkv_gate` / `ssm_beta_alpha`, the multi-token-prediction block left out),
  `qwen4exp` (Qwen4: as `qwen35`, and the hyper-connections' joined `hc_*_down_inject` split into their down and inject rows, the indexer's
  `q_proj` / `k_proj` joined, the experts' gate, up and down kept as the file's blocks, the n-gram table `per_layer_token_embd` read on the
  processor; the linear attention's output gate is a sigmoid), `gemma2` / `gemma3`
  (norms w + 1), `gemma4`, `llama` / `mistral3` (rotary row permutation of q / k), `t5` / `t5encoder`, and mmproj `clip`
  files of the Qwen VL towers and of Gemma 4 (`gemma4uv`: the pixels of a patch stored colour first, the position table axis first); GGUF files already in Hugging Face names are read as they are. Quantised blocks stay
  quantised (`components.quant.ggml`); a tensor no rule claims fails the read with its name. LoadTextEncoder's `mmproj`
  input takes the GGUF vision file of a GGUF VL encoder; a GGUF file with no tokenizer files beside it uses its own
  vocabulary (Gemma 4: read from its header with the marks and the chat template; else transformers' GGUF tokenizer reader).
- **Pictures and videos** (`CN/text/vision`): `encode(module, recipe, prompts, images=, videos=)` takes one entry per
  prompt (a picture, a list or None); the rendered prompt holds one `vision.processing.IMAGE` / `VIDEO` placeholder per
  picture / video. The release's processor (vendored `preprocessor_config.json` / `video_preprocessor_config.json`:
  Qwen2.5-VL patch 14, Qwen3-VL and Qwen3.5 patch 16, merge 2, temporal patch 2) expands each to `grid.prod() //
  merge**2` pad tokens (Qwen3-VL videos: a `<t seconds>` label per merged frame pair; `extras["fps"]`), and the
  forward runs through transformers' multimodal model class (features at the pads, deepstack, 3-axis rotary positions
  from the token types and the attention mask; a recipe's `positions` applies only without pictures). Pictures come
  as Graft images (`[H, W, C]` / `[1, H, W, C]`, 4 channels = RGBA), numpy or PIL. Outputs add `extras["image_pad_mask"]`
  and `extras["vision_mask"]` in the layout of `embeds`. Render helpers: `recipe.chat` (image / video items before the
  text), `recipe.template(text, image_block=, joiner=, image_text=, image_rule=)`; rules in `vision.resize`: `area`
  (Edit-Plus 384x384 area, multiple 32), `on_white` (Qwen-Image 2.1), `h3_canvas` / `h3_keyframes` (stretch the first,
  cover-crop the rest), `h3_video_frames` (reference-video sampling). `api.encode_ids(module, ids, taps, vision=)` runs
  an already tokenized presentation; `api.vision_inputs(family, images=, videos=)` and `api.tokens_per_image` build one.
- **Image encoders** (`api.load_image_encoder(path)`, `api.encode_images(encoder, images, hidden_layer=)`): CLIP ViT
  (`vision_model.*` + `visual_projection`; ViT-H/14 for Wan), SigLIP (729 tokens at 384 px) and SigLIP2 (NaFlex,
  `spatial_shapes`), sizes from the header, transformers classes, the release's image processor; returns
  `last_hidden_state`, `pooled`, `image_embeds` (CLIP projection) and `hidden` (`hidden_states[hidden_layer]`, Wan: -2).

### LLM generation (`CN/text/generate.py`)

- `load_llm(path, device=, storage=, mmproj=None) -> LLM`: the same builder as the text encoders with every layer (Gemma 4: the one of
  `text.encoders.gemma`, its scores through the soft limit of 30 in float32, pictures from its mmproj file; Gemma 3 is refused in words);
  `lm_head` read from the file (quantised formats through `components.quant`) or, when the file has none, tied to the
  input embeddings (refused for the untied releases, `UNTIED`: their files without `lm_head` are encoder exports);
  the vendored tokenizer; eos ids and sampling defaults from `<stem>.generation_config.json` or
  `generation_config.json` beside the file, else `<|im_end|>` / `<|endoftext|>`. Text only (no picture input yet).
- Qwen4 (`qwen4_moe`, 35b-a3b; the GGUF file or the safetensors release) is built with transformers' `Qwen4MoeTextModel`: its
  hyper-connections, sparse attention and indexer are transformers' code. Two parts are Graft's: `components.quant.experts.RoutedExperts`
  in place of its experts (the router and the shared expert stay transformers'; one token through its 8 chosen experts, the tokens of a part
  grouped by expert; each expert's matrices in the 4-bit kernel's form in a per-layer cache on the card, the most used kept), and the
  n-gram table, which stays in the file and is read on the processor. The vendored config (`configs/qwen4`) and Qwen3.5's tokenizer and
  picture processor; pictures through its mmproj file (`qwen3vl_merger`, 27 blocks, patch 16, merge 2).
- `load_llm(..., kernels=True)` is for a model that writes long answers (the built-in assistant; no node asks for it). The linears
  of a GGUF file are put in the form of torch's 4-bit CUDA kernel (`components.quant.kernels`, `formats/int4.py`): Q4_0, Q4_1 and
  Q4_K keep their codes (`int4`), every other type becomes 8-bit numbers in two 4-bit halves (`int4x2`), and the activations stay
  in bf16. A call with many tokens unpacks the weight on the card and runs one dense matmul. The embedding table stays in host
  memory as the file's blocks, also for a model whose output layer is tied to it, and `LLM.chat_template` is the file's own.
  `check` is called before every layer is loaded; raise in it to give the load up.
- `generate(llm, ids, sampling, stop=None, on_token=None, *, cancel=None, progress=None) -> str`: one sequence; `ids`
  token ids or a string (`chat_ids(llm, prompt, system=, **template)` renders a user turn with the release's chat
  template). `sampling` keys (`Sampling`; unknown keys refused, the LLM's defaults under them): `max_new_tokens`
  (512), `greedy`, `temperature` (0 = greedy), `top_k` (0 off), `top_p` (1 off), `min_p` (0 off),
  `repetition_penalty` (1 off), `seed` (a CPU generator per call: the same seed draws the same tokens), `cache`
  (KV cache, default on; off recomputes the sequence every token), `eos`, `logits_fn(ids, logits)`. Stop strings cut
  the result and are never streamed; `on_token(delta)` gets text deltas (no partial character or stop string);
  `cancel()` runs before every forward, so a cancel ends generation within one token. `generate_ids` is the same on
  ids. Greedy output equals transformers' `generate` bit for bit (bf16, with and without the cache).
- `generate_with(ctx, handle, ids, sampling, stop, on_token)` inside a node: the model manager places the LoadLLM
  handle, progress per token (activity `generate`, the text so far as the message), `ctx.check_cancelled` per token.
- Packs whose LM is not a transformers decoder (audio LMs) subclass `LLM`: `step(ids [1, n], cache) -> logits [1, V]`
  (float32) and `new_cache()`.
- **LoadLLM**`(file: ModelFile<text_encoder>, weight_dtype, device auto|gpu|stream|cpu) -> Opaque<graft.core.llm>` (a model
  handle, loader `graft_core.llm`; the same files as LoadTextEncoder).

## 5. Shared call sites

- `CN/components/attention.attention(q, k, v, *, mask, causal, scale, layout)`: every network's attention; its one
  backend is `F.scaled_dot_product_attention` (bit-identical to calling it directly); `hf_impl()` is the transformers
  `attn_implementation`.
- `CN/patches`: `point(name, hidden, ctx)` at the family's `patch_points` and `run_blocks(name, hidden, ctx, blocks)`
  around the block loop (`hidden` may be a tuple); both are no-ops until `attach(name, patch)` / `set_runner(name, fn)`,
  so the plain loop's output is unchanged. **Model patches** (`CN/patches/model_patch`): a plugin registers a kind
  (`register_kind(name, detect, build, attach)`: recognise the file, build its module, return `{point: fn}` for a run);
  `ApplyModelPatch` lists the file on the model's `model_patch` sampler hook, whose run joins the patch modules to the
  network's model use, attaches at the points and detaches when the run ends.

## 6. Sampling: shifts, references and hooks (`CN/sampling`, `CN/conditioning/references.py`)

- **Latents of any rank.** The layout's kind fixes the rank the Sampler takes (`[B,C,h,w]` image, `[B,C,T,h,w]` video,
  `[B,C,L]` audio); masks of any rank are resized by `CN/latent/masks.mask_for`. A latent with `parts` (joint
  audio-video) goes through the same `sampling.run.sample`: a run holds one `Part` per tensor and an ordinary latent is a run with one, so every
  setting below works for both: one ModelSampling and sigma schedule per part (the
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
  bytes: the CFG batch (4) is halved until 1.5x the estimate fits free VRAM. In the sampler `descriptor["call"]` holds what
  the shape does not say (`sampling.run.with_call`): per prompt its text tokens and the latent sizes of its references, and
  whether the latent is masked.
- **What the network reads.** An adapter names in `reads` the inputs of other nodes it uses: keyword arguments of extensions (`extra`) and
  extras a node put on the prompts with `settings.with_inputs(entry, title, extras)` (a start picture, a control video, a guidance value).
  What it does not name gives one warning on the Sampler with that node's title. `models.keywords(module, *own)` takes the names from a
  network's signature, `models.taken(extra, names)` drops the rest. Every family of Graft's packs has `reads`
  (`tests/test_unread_inputs.py`); a plugin family without it gets no such warning.
- **Hooks.** `extensions.register_hook(id, factory)` + `extensions.with_hook(descriptor, id, **params)` put a hook on a
  model (`sampler_hooks`); hooks and conditioning extensions may define `sigmas(sigmas, ms)` (post-process the schedule)
  and `model_call(call, x_in, t, sigma, rows, extra)` (wrap the per-step network call). All methods: control-media.md §8. The Sampler's optional
  `sigmas: List<Float>` input replaces the scheduler's schedule.
- **CFG modes and experts** (`guidance.GuidanceSpec`, from the descriptor's `sampling` block over `SamplingDefaults`):
  `cfg_mode` (the formula is `sampling.cfg.cfg_mix`, also for the packs with a sampler of their own) standard (u + s(c − u)), true_cfg (the same, each token rescaled to the conditional prediction's norm:
  channels × the adapter's `token_patch`, Qwen-Image), from_cond (the same as standard, computed as c + (s − 1)(c − u): the last bit
  is that of releases which write it so, Krea 2 / Z-Image), none (one pass, whatever CFG says); s = 1 runs one pass in each. A model that is
  `distilled` for one pass runs two when CFG and a negative prompt ask for it, with a warning; `cfg_normalization` k caps the guided prediction's norm per item at k × the conditional one's;
  `cfg_truncation` p runs one pass once 1 − t > p; `uncond_skip_layers` gives the unconditional side its own call
  with `extra["skip_layers"]`; `output_heads` (descending sigmas) gives every call `extra["output_head"]`. Adapters
  that opt into these read the extras. `experts` (high noise first, `until_t`) with the Sampler's `model_2`: each
  step runs the expert of its model time (flow: σ) with `cfg` / `cfg_2`, the samplers' history carried over; each
  expert is placed in its own model use. Hooks and extensions may define `entry_weights(entries, like, sigma)`
  (per-entry weights of one CFG side; default: the entries' strength / mask / area extras, equal for plain entries)
  `mix(step)` and `guide(step)` (`GuideStep`). Per step one CFG formula acts, then CFG rescale, then every `guide`. The formula is the
  family's own `mix` (`own_formula = True`: LTX guidance, HuMo, InfiniteTalk), else the last `mix` wired (APG, CFG-Zero*, TCFG, FreSca,
  Perp-Neg), else the `cfg_mode`. `step.predict(entries, extra)` runs one more pass; `step.formula(cond, uncond, less)` is the `cfg_mode`.
- **No setting is ignored in silence** (`CN/sampling/settings.py`). `Ledger` notes which hooks and extensions of a run changed something, and
  the others are named in a warning on the node with the reason: one pass only, another formula before them, inputs the network does
  not read (`reads`, above), or what their `idle()` says. The run goes on; it is refused only where its result would be broken. A node that writes a descriptor key the samplers read themselves
  (`attention`, `compile`, `sampling`) also writes it down with `settings.note`. A node that samples by itself calls `settings.unread` (toolkit:
  `unread_settings`). `tests/test_settings_matrix.py` runs every setting on every family on tiny networks; a new family or a new node
  that takes and returns a model or a conditioning fails it until it has an answer there.
- **LoRA mapping helpers.** `FamilySpec.lora` builds the indexes; `targets.split_into_fused(index, "qkv",
  ("to_q", "to_k", "to_v"), rows=None)` adds split names that land in their rows of a fused module (`Target.into`;
  merge, side path and bias in those rows only; DoRA there is refused). File keys may carry PEFT's
  `base_model.model.` wrapper and `lora_A.default` names. A clip handle's towers are found under CLIP-L / CLIP-G /
  T5 and the family's `TextSlot` names; the clip index's keys are the file namespaces it takes. DiT families build
  their index with `vocab.vocab_index(component, weight_shapes(meta_network), vocab.VOCABS[<name>], live="auto")`
  (names of the other world, fused / split / reordered rows, DiffSynth's per-head rows as a `styles` entry);
  `side_inputs.register_lora_inputs(arch_root, reader)` lets a family read what a LoRA file's metadata asks for (LTX IC-LoRA
  reference inputs) from the patched model's `lora_inputs`.
- **References.** `references.add(cond, latent, desc=, src_bbox=, tgt_bbox=)` (node `ReferenceLatent`) appends to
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
  `guides.register_guide_mapper(family, fn(guides, layout, frames))`; `map_guides(arch, guides, frames)` resolves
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
`python -m graft_core_dev.checks.stream_devices`: encoders, language models and VAEs on a stand-in card
(`graft_core_dev.tiny.fake_cuda`, no GPU needed), whole and streamed with all, some and no blocks resident, against the
plain CPU run bit for bit.
`python -m graft_core_dev.streamed [family or case ...]`: the chains of every family harness on the same stand-in card, every model
whole and then with every block streamed: the same results bit for bit, and no block's weight used outside the block's own call.
Networks that no harness runs have a case in their pack's `dev/**/streamed_cases.py`. In CI as `test_streamed_families.py`, which
fails for a loader or a node with `ctx.models.get` that neither runs.
`python -m graft_core_dev.tiny.legacy --save|--compare` hashes tiny SDXL and FLUX.1 chains (EmptyLatent, Sampler,
SamplerAdvanced, LatentUpscale, VAE encode / decode, inpaint) for changes that must keep those outputs identical.
