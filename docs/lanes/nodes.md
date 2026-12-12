# Lane nodes — notes

Owned by the nodes lane (see [PLAN.md](../PLAN.md) §3). Each package agent appends one section:
package id, what was built, evidence paths under `$LEAXER_EVIDENCE_DIR/<package>/`, deviations from
the contracts, the inbox requests it handled or rejected (and why), open items. Requests to other lanes
are not written here: they go to the owning lane's inbox, `$LEAXER_INBOX/<owning lane>.md`.

## N1 — SDXL parity gate (2026-12-12)

**Built** (all under `python/plugins/leaxer-core/src/leaxer_core/`, standalone, no SDK):

- `configs/`: SDXL UNet / VAE / scheduler configs, CLIP-L and CLIP-G text configs, CLIP tokenizer settings,
  each folder with its upstream licence; `SOURCE.md` lists provenance. `configs/__init__.py` loads configs and
  the tokenizer offline (self-check against reference ids). One tokenizer folder serves both encoders (CLIP-G
  differs only in pad id 0, applied by the encoder code).
- `loading/`: `state_dict` (header-only reads, one-pass safetensors read, prefix split), `meta` (meta init +
  `load_state_dict(assign=True)` with a strict missing/unexpected report), `keymap` (LDM -> diffusers UNet
  map traced from diffusers' `convert_ldm_unet_checkpoint` with meta probes: 1680 of 1680 parameters traced),
  `vae` (layout from the header, both decoder-only kinds, decode), `sdxl` (one read, split into UNet /
  CLIP-L / CLIP-G / VAE, diffusers converters, prediction from `v_pred` / `ztsnr` markers, non-SDXL refused).
  Importing `loading` sets the Hugging Face libraries offline unless the caller set the variables.
- `tools/parity/`: sigma tables (scaled_linear, zero-terminal-SNR with final abar 4.897e-8), normal and karras
  schedules, eps / v / v-ztsnr denoiser with CFG, euler, dpmpp_2m, dpmpp_2m_sde (k-diffusion rules, MIT,
  attributed), CPU noise with item replay, Brownian-tree noise on CPU, prompt parser (weights, nesting, escapes,
  BREAK) and 75-token chunk packing, SDXL text encoding (hidden state at `last_layer` without final norm,
  CLIP-L pad 49407 / CLIP-G pad 0, pooled from CLIP-G's first chunk, comfy and a1111 weighting), kohya / LoCon
  mapping through the traced map, merge with CPU backups and bit-exact unmerge.
- `tools/`: `sigma_tables`, `lora_report`, `make_decoder_only_vae`, `sdxl_gate` (run as
  `python -m leaxer_core.tools.<name>`; the gate under the GPU lock).

**Evidence** (`$LEAXER_EVIDENCE_DIR/N1/`):

- `sigma_tables.txt` — eps sigma_max 14.6146 / sigma_min 0.0292, ztsnr sigma_max 4518.76; closed form max rel diff
  5.5e-8; diffusers `alphas_cumprod` max rel diff 1.3e-5 (its float32 cumprod); normal and karras schedules and
  timesteps match diffusers (1.3e-5) except the ztsnr start (diffusers clamps the last abar to 2**-24, sigma_max 4096;
  karras from 4096 with our formula matches diffusers to 1.3e-5).
- `lora_report.txt` — six local SDXL LoRAs (LyCORIS LoCon with 38 3x3 conv adapters, kohya LDM-named,
  diffusers-named): 0 unmatched, 0 unsupported, 0 shape errors; exit 0.
- `grid-samplers.png` (+ the six single renders) — eps and v-ztsnr checkpoints x euler/normal, dpmpp_2m/karras,
  dpmpp_2m_sde/karras, 1024², 28 steps, fixed seed; all six follow the prompt and look clean.
- `sdxl_gate.log` — load times, prediction detected (eps / v_ztsnr), per-render latent hashes, same seed twice
  identical for all three samplers on both models (one process; the cross-process check is
  `determinism-second-process.txt`, added by the gap pass below), CPU noise item
  replay equal to the batch item and after the move to the GPU, convergence tables, text checks, LoCon report,
  VAE layouts, peak VRAM 9.1 GiB.
- `eps-convergence.png`, `vpred-ztsnr-convergence.png` — dpmpp_2m 20, euler 20/40/80/160, dpmpp_2m 160:
  euler converges to the dpmpp_2m image: distances to the dpmpp_2m 160 reference fall with every doubling at cfg 1
  and at the working cfg; at cfg 1 euler at 2k steps is within 1.2-1.3x of dpmpp_2m at k up to 80 steps (2.9x at
  160, where dpmpp_2m is already close to the reference).
- `eps-text.png` — plain, `(x:1.4)`/`[x]`/`((x))` comfy and a1111 weighting, BREAK (3 chunks, 231 tokens),
  clip skip -1.
- `vpred-ztsnr-locon.png` — LoCon at 0 / 0.5 / 1.0 through the traced map; unmerge restores the base latent hash.
- `vpred-ztsnr-vae-decoders.png` — one latent through the checkpoint VAE, a decoder-only file that still has an
  encoder, and a truly encoder-less copy (written by `make_decoder_only_vae` into the scratch dir): both kinds
  load, the encoder-less one leaves 108 encoder-side parameters on meta with capability `encoder` false, and
  both decode to identical images.

**Deviations and findings**

- The gate's numerics live in `tools/parity/` (N1 owns `configs/`, `loading/`, `tools/`). N3, N4 and N5 should
  move them into `sampling/`, `conditioning/` and `loras/` rather than re-implement them.
- **Gap: `configs/clip-l/tokenizer/vocab.json` and `merges.txt` are not committed.** The unmodified CLIP BPE files
  trip the local commit guard on a dictionary word; the guard was not bypassed. They exist untracked in the nodes
  worktree; a request is in the integration inbox. Until resolved, a fresh checkout raises a clear error in
  `configs.clip_tokenizer()`. They are also far over 700 lines (vendored data, not code).
- transformers 5 `CLIPTextModel` no longer wraps a `text_model`; `loading.sdxl.adapt_text_keys` / `text_tower`
  handle both layouts and the LoRA index keeps kohya's `text_model_*` names. The vendored tokenizer must be built
  with `from_pretrained(<folder>)`; the `vocab_file=` constructor silently maps every word to one id in v5.
- Clip skip -1 (last layer without final norm, the reference tools' rule) makes the eps checkpoint render noise:
  CLIP-G's last pre-norm layer has RMS 3.9 vs 0.74 at -2. N4's clip skip pair will show the same; whether -1
  should apply the final layer norm is an open question for H2.
- Timesteps come from log-sigma interpolation (contract); the reference tool picks the nearest table index, a
  small parity knob for H2.
- High-CFG ODEs converge slowly (distances shrink ~0.7-0.85x per doubling at cfg 4.5-5.5, vs 0.35-0.7x for
  dpmpp_2m at cfg 1); a scratch run with fp16 and fp32 UNets gave the same numbers, so this is the guided ODE,
  not precision.
- VAE `encoder` capability requires `encoder.*` and `quant_conv.*` (stricter than types.md §6); request sent to
  the core inbox. The two local "decoder-only" files carry full encoder + quant conv keys (first kind); the
  second kind was synthesised.
- H2 (ComfyUI reference renders) was not run: no owner-approved reference PNGs were supplied.

**Inbox**: nodes inbox had no requests. Sent: integration (tokenizer files vs commit guard), core (VAE `encoder`
capability rule, marker and SDXL-check facts).

**Open items**: commit the two tokenizer files once the guard decision is made; promote `tools/parity` code into
the node packages (N3-N5).

## N1 — gap pass (2026-12-12)

**Built**

- `tools/parity/lora.py`: `adapter_kind()` calls a group plain LoRA only when its suffixes are exactly
  `lora_down.weight`, `lora_up.weight` and optionally `alpha`. `dora_scale` is reported as `dora`, and any
  other extra suffix as `lora with extra <suffix>`. Both count as unsupported, so the gate refuses to merge
  such a file. Before this change, a DoRA group was merged as plain LoRA and its scale was dropped (N5 builds
  on this).
- `tools/lora_report.py`: the exit status is 1 whenever `MappingReport.ok` is false, which now includes
  unsupported adapters. It agrees with the check the gate uses.

**Evidence** (`$LEAXER_EVIDENCE_DIR/N1/`)

- `lora_report-gaps.txt`: the six local SDXL LoRAs still give 0 unmatched, 0 unsupported and exit 0 with the
  stricter kind rule. A synthetic three-group file copied from the LoCon gives exit 0. The same file with
  `dora_scale` added to one group and an unknown suffix added to another reports `(dora)` and
  `(lora with extra extra_scale)` as unsupported and exits 1. The synthetic files are in the scratch dir.
- `determinism-second-process.txt`: each checkpoint was re-rendered in its own fresh process (PIDs printed)
  with the gate's settings. All six sampler latent hashes match the hashes in `sdxl_gate.log`, which came
  from the gate's earlier, separate process. Same seed therefore gives identical latents across processes
  as well as within one. The N1 section above originally stated this without a transcript. It now points
  here.

**Deviations**

- node-catalog.md §4.2 says `open_state_dict(path)` reads safetensors or GGUF. In N1,
  `loading/state_dict.py` reads only safetensors and refuses GGUF (and pickles) with
  `WeightsFormatError`. N1 had no GGUF input. GGUF reading through the `gguf` reader is left explicitly to
  N2, whose row owns the GGUF transformer and T5 paths. N2 should extend `open_state_dict` (or add the GGUF
  loader that the error message names) so that §4.2 holds.

**Inbox**: the nodes inbox had no requests. In the integration inbox, a follow-up was added under N1's
tokenizer request.

**Open items**

- **Still blocking: `configs/clip-l/tokenizer/vocab.json` and `merges.txt` are not committed.** There is no
  coordinator or owner decision on the guard request in the integration inbox yet. A commit attempt in this
  pass was blocked by the guard again (two vocabulary entries and several merges). The guard was not bypassed,
  and the files were not altered or re-encoded to get past it. They are still untracked in the nodes
  worktree. Once a route is approved they need one commit, unmodified. They are covered by
  `clip-l/tokenizer/LICENSE` and the `SOURCE.md` row. Until then a fresh checkout raises
  `FileNotFoundError` in `configs.clip_tokenizer()`, and every CLIP text-encoding path fails from a clean
  tree.
- H2 (ComfyUI reference comparison) was not run because no owner-approved reference PNGs were supplied.

## N1 — tokenizer pass 3 (2026-12-12)

**Built**: nothing new. This pass only had the tokenizer gap to close, and that gap needs a decision first.

**Evidence** (`$LEAXER_EVIDENCE_DIR/N1/`)

- `tokenizer-guard-pass3.txt`: the SHA-256 values of the untracked `vocab.json` and `merges.txt` are unchanged.
  A guarded commit of exactly those two files was blocked again (exit 1), and the files were unstaged.
  `configs.clip_tokenizer()` raises `FileNotFoundError` on a clean `git archive HEAD` checkout. In the
  worktree, which still has the files, it returns the reference ids `[320, 1125]` for "a photo".

**Inbox**: the nodes inbox had no requests. In the integration inbox, a third follow-up was added under N1's
tokenizer request. That inbox still has no coordinator or owner decision.

**Open items**

- **Still blocking: `configs/clip-l/tokenizer/vocab.json` and `merges.txt` are not committed.** The guard was not
  bypassed, and the files were not altered or re-encoded. Once a decision is recorded, they need one commit,
  unmodified.
- H2 was not run because no owner-approved reference PNGs were supplied. GGUF in `open_state_dict` is left to N2
  (see the deviation above).

## N1 — tokenizer pass 4 (2026-12-12)

**Built**: nothing new. The only gap was the commit of the CLIP BPE files, and that still needs a decision.

**Evidence** (`$LEAXER_EVIDENCE_DIR/N1/`)

- `tokenizer-guard-pass4.txt`: the SHA-256 values of the untracked `vocab.json` and `merges.txt` are unchanged.
  A guarded commit of exactly those two files was blocked again (exit 1), and the files were unstaged. The
  integration inbox still has no DONE or REJECTED mark and no coordinator or owner decision on the N1 requests.
  `configs.clip_tokenizer()` raises `FileNotFoundError` on a clean `git archive HEAD` checkout. In the worktree,
  which still has the files, it returns the reference ids `[320, 1125]` for "a photo".

**Inbox**: the nodes inbox had no requests. In the integration inbox, a fourth follow-up was added under N1's
tokenizer request.

**Open items**

- **Still blocking: `configs/clip-l/tokenizer/vocab.json` and `merges.txt` are not committed.** The guard was not
  bypassed or edited, and the files were not altered or re-encoded. Once a route is recorded, they need one commit,
  unmodified. These two files are the only untracked files on the branch.
- H2 was not run because no owner-approved reference PNGs were supplied. GGUF in `open_state_dict` is left to N2.

## N2 — FLUX gate (2026-12-12)

**Built** (under `python/plugins/leaxer-core/src/leaxer_core/`, standalone, no SDK):

- `configs/`: `flux1-dev/`, `flux1-schnell/` (diffusers `FluxTransformer2DModel` configs, differing only in
  `guidance_embeds`), `flux-ae/` (16-channel `AutoencoderKL`, scale 0.3611 / shift 0.1159, no quant convs), all
  written from the reference implementation's parameters (the hub repositories are gated); `t5-xxl/` (T5 v1.1 XXL
  `T5EncoderModel` config, tokenizer settings); `LICENSE-Apache-2.0.txt`; README and SOURCE rows.
  `configs.t5_tokenizer()` loads the T5 tokenizer offline and checks the reference ids for "Hello world". FLUX's
  CLIP-L reuses N1's `clip-l/` config (same CLIP ViT-L/14 text tower).
- `loading/gguf.py` + `state_dict.py`: `read_header` / `open_state_dict` read GGUF (quantised tensors stay
  `GGUFParameter`, plain ones in torch order), closing N1's GGUF deviation; `write_safetensors` streams tensors to
  a temporary file. Importing `loading` keeps diffusers' hub-fetched GGUF CUDA kernels off by default.
- `loading/quant.py`: `load_quantized` swaps each linear by its file format (`GGUFLinear` for GGUF blocks,
  `CastLinear` for fp8 or other non-compute dtypes), upcasts norms, biases and embeddings once to bf16 ("fp8
  norms/biases upcast"), and fails listing any parameter left unfilled.
- `loading/vae.py`: latent width from `decoder.conv_in`; autoencoders without quant convs load; the `encoder`
  capability needs `quant_conv` only where the architecture has quant convs; the FLUX or SDXL config is chosen
  from the layout.
- `flux/`: `transformer` (fp8 e4m3fn/e5m2, bf16/fp16, GGUF; one read, diffusers' converter, dev/schnell from
  `guidance_in.*`), `t5` (fp16 / fp8 / GGUF kept in storage format; llama.cpp key map of node-catalog §4.6 with
  the without-target / unfilled report; gated FFN class without the cast to `wo`'s storage dtype), `text`
  (CLIP-L pooled over 77 tokens, T5 padded to 512 dev / 256 schnell without a mask, markup stripped), `ae`,
  `sampling` (flow schedule with the resolution-dependent shift, schnell unshifted, 2x2 packing and ids, velocity
  denoiser with distilled guidance, Euler from CPU noise).
- `tools/`: `convert_flux` (bf16 / e5m2 / e4m3fn copies into `$LEAXER_SCRATCH_DIR/flux`, refuses model roots,
  the source folder and the repository), `t5_report`, `flux_gate`; `parity/images.grid` takes a label width.

**Evidence** (`$LEAXER_EVIDENCE_DIR/N2/`):

- `convert_flux.log`: the local dev GGUF Q8_0 transformer converted to bf16 (22.17 GiB, 780 bf16 tensors) and fp8
  e5m2 (11.09 GiB, 314 e5m2 weights, 466 bf16 biases/norms), 0 values clamped, both read back as FLUX.1 dev with
  19/38 blocks. Appended: output folders inside the model root and inside the repository are refused (exit 1,
  nothing created).
- `flux_gate.log` (final run): schedule section (dev sigmas against diffusers' `FlowMatchEulerDiscreteScheduler`
  max diff 6e-8, mu 1.15 at 1024x1024 and 1.1256 at 1216x832; schnell `[1, 0.75, 0.5, 0.25, 0]`, diff 0); the T5
  report; per variant load report, resident VRAM, per render s/step, peak VRAM and latent hash; summary:

  | variant | resident VRAM | s/step at 1024x1024 | peak |
  |---|---|---|---|
  | dev fp8 e4m3fn | 11.16 GiB | 0.632 | 11.64 GiB |
  | dev GGUF Q8_0 | 11.97 GiB | 0.684 | 12.51 GiB |
  | dev GGUF Q4_K_S | 6.38 GiB | 0.794 | 6.97 GiB |
  | dev bf16 (converted) | 0 (block-level group offload; 22.17 GiB does not fit the free VRAM) | 0.915 | 1.73 GiB |
  | dev fp8 e5m2 (converted) | 11.16 GiB | 0.630 | 11.64 GiB |
  | schnell fp8 e4m3fn, 4 steps | 11.15 GiB | 0.592 | 11.61 GiB |

  dev: 20 steps, guidance 3.5, T5 512; schnell: 4 steps, no guidance, T5 256; seed 42. s/step is the mean transformer
  call (with CUDA sync) excluding the first step. The GGUF Q8_0 run and the bf16 conversion of the same file give
  bit-identical latents for all three images (two different loaders: `GGUFLinear` vs plain bf16 linears under group
  offload). All latent hashes are identical to an earlier full gate run in a separate process.
- `grid-variants.png` (+ 18 single PNGs): rows = the six variants, columns = fox 1024x1024, neon sign 1216x832
  ("LEAXER" spelled correctly in every row), reading nook 832x1216. All renders are clean and follow the prompt; the
  dev rows share composition, Q4_K_S and e5m2 differ in small details, schnell differs as expected.
- `grid-t5.png`: prompt 1 on the dev fp8 transformer with T5 fp16, fp8 and GGUF Q8_0 conditionings: same
  composition, small detail changes.
- `t5_report.txt` (standalone run): every T5 file loads with 0 GGUF tensors without a target and 0 unfilled encoder
  parameters (GGUF: 219 tensors mapped, 168 GGUF linears, 4.83 GiB held; fp8: 4.56 GiB; fp16: 8.87 GiB). Against the
  fp16 encoder (bf16 compute), prompt 1 / prompt 2: GGUF Q8_0 cosine 0.9798 / 0.9959, lowest real-token cosine
  0.9964 / 0.9919, max abs diff 3.02 / 2.80 (reference max abs 7.0 / 6.8); fp8 cosine 0.9344 / 0.9745, max abs diff
  3.53 / 3.85. fp16 in bf16 vs fp32 compute: cosine 0.9995 / 0.9994.
- `tokenizer-guard.txt`: the guarded commit of the T5 `tokenizer.json` blocked (see open items).

**Deviations**

- fp8 transformers and T5 use `CastLinear` (fp8 storage, bf16 compute per call) instead of diffusers'
  `apply_layerwise_casting`: its name-based `norm` skip also skips the AdaLN modulation linears (≈ 3.2 B
  parameters), and it casts biases back to fp8 after every call. GGUF transformers go through the same single path
  (GGUF reader, diffusers' converter, `GGUFLinear`) instead of `from_single_file`. node-catalog §4.2 / §4.6 were
  updated in the same commit as the loaders.
- The row lists `flux/`, `configs/`, `tools/`; N2 also changed `loading/` (GGUF reader N1 left to N2, the shared
  quant module, FLUX AE layout) and `tools/parity/images.py` (label width). Same lane.
- The converted bf16 and e5m2 files come from the local dev GGUF Q8_0 file, the most precise local dev source
  (8-bit blocks with per-block scales, vs 3 mantissa bits in fp8 e4m3fn). fp8 targets keep biases and norm scales
  in bf16.
- T5 computes in bf16 for every storage format (fp16 compute overflows in T5 v1.1); the comparison adds an fp32
  compute reference.
- ~~`flux/text.py` imports the prompt parser from `tools/parity/prompt.py` until N4 moves it into `conditioning/`.~~
  Incomplete as first written: `flux/sampling.py` also imported `cpu_noise` and `sample_euler` from
  `tools/parity/samplers.py`. Both dependencies are removed in the N2 gap pass below.

**Findings**

- T5 is sensitive to weight precision: weight-level relative error is 0.55 % (Q8_0) and 2.7 % (fp8) against fp16,
  but the encoder output drifts more, mostly on padding positions. ~~(real-token cosines stay ≥ 0.99 for Q8_0)~~
  This was wrong. It held only for the standalone `t5_report.txt` run (two prompts at length 512). In
  `flux_gate.log` the lowest Q8_0 real-token cosine is 0.944, and fp8 drops to 0.165. Both are on the nook prompt
  at length 256. See the N2 gap pass below for the corrected numbers and the cause.
- Importing bitsandbytes (pulled in by diffusers) on a CPU-only path tries to fetch a kernel from a hub; the
  offline defaults of `leaxer_core.loading` blocked it. N6 (NF4) should keep the offline defaults.
- A 16-channel autoencoder without quant convs from another family would match the FLUX AE layout by keys alone;
  `flux.ae` cannot tell them apart (relevant for K3 detection if such families are added).

**Inbox**: the nodes inbox had no requests. Sent: integration (T5 `tokenizer.json` blocked by the guard, same cause
as N1's CLIP request), core (VAE `encoder` capability rule for autoencoders without quant convs).

**Open items**

- ~~**Blocking: `configs/t5-xxl/tokenizer/tokenizer.json` is not committed.**~~ Resolved: the coordinator committed
  it with N1's two CLIP files in a7401cd (see the N2 gap pass). Original text: two vocabulary entries match the commit
  guard's dictionary-word pattern; the guard was not bypassed and the file was not altered. It is untracked in the
  nodes worktree next to N1's two CLIP files. Until a route is decided, a fresh checkout raises `FileNotFoundError`
  in `configs.t5_tokenizer()` and FLUX text encoding cannot run from a clean tree.
- NF4, memory modes (incl. group offloading with GGUF), img2img and inpaint are N6. No FLUX LoRA (N5).
- No comparison against ComfyUI renders (H1/H2): no owner-approved references.

## N2 — gap pass (2026-12-12)

**Built**

- Library code no longer imports the gate tools. `tools/parity/samplers.py` moved unchanged to
  `sampling/samplers.py` (samplers, `cpu_noise`, Brownian-tree noise, `run_sampler`), and `tools/parity/prompt.py`
  moved unchanged to `conditioning/prompt.py`. `flux/sampling.py`, `flux/text.py` and the SDXL gate tools import them
  from there (3fef685). N3 and N4 extend these modules instead of moving them again.
- One prefix helper. `loading/state_dict.py` gains `strip_prefixes` (every key, first matching prefix removed) and
  `select_prefix` (only the keys under the first prefix present). Both are built on `split_by_prefix`, which now
  passes any value type through. The loops in `flux/ae.py`, `flux/t5.py` `read_t5_state`, `flux/text.py`
  `load_clip_l` and `flux/transformer.py` `strip_prefix` are removed, and `convert_flux` uses the shared helper
  (b16d872).
- `tools/t5_report.py` labels each job `prompt N, length L`, where N counts distinct prompts. The gate log therefore
  shows prompts 1-3 at 256 and 512, not "prompt 1-6". The lowest real-token cosine also names its token position
  and text (48c3762).

**Evidence** (`$LEAXER_EVIDENCE_DIR/N2/gap-pass/`)

- `flux_gate.log`: the full FLUX gate was re-run after the refactors. It covers the same six variants, three prompts
  and seed. All 20 latent hashes are identical to the earlier `N2/flux_gate.log`, so the moves and the prefix helper
  change no numerics. Resident VRAM is identical, and peak VRAM and s/step differ by at most 0.013. The T5 section has the new labels.
- `grid-variants.png` (+ 18 PNGs, `grid-t5.png`): looked at. The images match the earlier grid, and "LEAXER" is
  spelled correctly in every row.
- `library-imports.txt`: importing every `flux` module loads no `leaxer_core.tools` module, and grep finds no
  `leaxer_core.tools` import in `flux/`, `loading/`, `sampling/`, `conditioning/` or `configs/`.
- `t5-fp8-outlier.txt`: a diagnostic of the nook prompt at lengths 256 and 512 (scratch script, not committed).
  For each T5 variant it prints per-token cosines, norms, the cosine of the worst token at every block, and the
  final-norm weights on that token's largest dimensions.
- `tokenizer-clean-checkout.txt`: a `git archive HEAD` checkout, with imports resolved from it, loads
  `t5_tokenizer()` (`[8774, 296, 1]` for "Hello world") and `clip_tokenizer()` (`[320, 1125]` for "a photo"). It
  builds FLUX T5 ids. The three committed blobs have the requested SHA-256 values, and no files are untracked.

**Corrected T5 numbers** (`gap-pass/flux_gate.log`; lowest real-token cosine against fp16 in bf16 compute)

| prompt | length | GGUF Q8_0 | fp8 e4m3fn |
|---|---|---|---|
| 1 fox | 256 / 512 | 0.9960 / 0.9964 | 0.9664 / 0.9748 |
| 2 sign | 256 / 512 | 0.9837 / 0.9919 | 0.9251 / 0.9706 |
| 3 nook | 256 / 512 | **0.9444** / 0.9947 | **0.1649** / 0.9786 |

Q8_0 does not stay at or above 0.99 on real tokens: it falls to 0.984 (sign) and 0.944 (nook) at length 256.

**Finding: the fp8 T5 outlier** (nook, length 256, token 22 `▁of`; fp8 0.165, 0.180 against fp32 compute; Q8_0 0.944)

- This is one token. The next-lowest fp8 real-token cosine on that prompt is 0.963, and the median is 0.991.
- Cause: on that token the last encoder block produces massive activations. Pre-norm RMS is 2221, with three
  dimensions near ±26 000, compared with an RMS of 130 for the worst token at length 512. T5's final RMSNorm almost
  zeroes those dimensions (weights near 1e-4; the fp8 file stores them as 0), but they still dominate the RMS it
  divides by. The token's normalised output is therefore small: norm 1.99, against a median of 7.29 over real tokens.
- The fp8 encoder tracks the reference up to the last block: cosine at least 0.97 at every block, 0.978 just before
  the final norm. Its absolute error on the token (diff norm 2.58) is the largest of any real token but only 2.6x
  the median (1.00). A normal-sized error on a very small vector gives the 0.165 cosine. Q8_0 shows the same effect
  more weakly (diff norm 0.66, cosine 0.944).
- The same prompt at length 512 has no such token (fp8 at least 0.979), so how many pad tokens follow changes the
  activation. This fits the documented unmasked-padding behaviour.
- ~~Image impact is not measured. Length 256 is schnell's length, and the gate renders schnell with fp16 T5. The fp8
  and Q8_0 T5 renders in `grid-t5.png` are dev at length 512. An fp8-T5 schnell render of this prompt is left to N6,
  which owns the encoder memory modes.~~ Measured in N2 gap pass 2 below.

**Deviations**: `sampling/samplers.py` and `conditioning/prompt.py` exist before N3 and N4. They are the N1 gate's
numerics, moved without changes, and N3/N4 build on them.

**Inbox**

- The integration inbox has the coordinator's DONE for the tokenizer requests. The three files are in a7401cd, the
  coordinator's commit, and are unmodified.
- In the nodes inbox, K3's VAE rule (an AE without quant convs gets the `encoder` capability from `encoder.*`) agrees
  with `loading/vae.py`. The gate prints `encoder capability True` for the FLUX AE. N2 needs no change, and the entry
  is left for N4. W4 (model manager, for N6) and K4 (manifests, for N3-N8) do not concern the standalone N2 gate and
  are left for their packages.
- Sent to integration: the FLUX loader commit added a card-size detail to `docs/contracts/node-catalog.md`, which a
  follow-up commit removed again, so it stayed in the branch history. Request: squash the follow-up into the loader
  commit before landing, as the coordinator decides. This pass did not rewrite history. Resolved in N2 gap pass 2
  below.

**Open items**

- ~~The history fixup of the loader commit is waiting for the coordinator, who has the request in the integration inbox.~~
  Done in N2 gap pass 2.
- There is still no comparison against ComfyUI renders (H1/H2), because no owner-approved references were supplied.

## N2 — gap pass 2 (2026-12-12)

**Built**

- History fixup, at the coordinator's call (the request in the integration inbox). The follow-up commit that dropped
  the card-size detail from `docs/contracts/node-catalog.md` §4.2 was squashed (fixup) into the FLUX loader commit.
  The rebase rewrote that commit and every later one on lane/nodes, including the coordinator's tokenizer commit.
  The resulting tree is identical to the tree before the rebase, and no other branch contained the rewritten commits.
  New hashes: loader cf4c2d6, flow sampling 2973a09, conversion tool 90fece8, T5 report 665d455, FLUX gate b724af3,
  N2 notes 897ead9, sampler/prompt move 3fef685, prefix helper b16d872, tokenizer vocabularies a7401cd, T5 report
  labels 48c3762, gap-pass notes 1951ff7. The hashes in the sections above were updated to match.
- `tools/flux_gate.py`: the first schnell variant now renders every prompt with the fp8 and GGUF Q8_0 T5
  conditionings at its own length (256), as the first dev variant does for prompt 1 at 512. Each extra render
  prints its latent RMS difference to the fp16 T5 render. The AE section prints the mean absolute pixel difference
  and PSNR against the fp16 T5 image. `grid-t5.png` has one row per prompt and transformer kind.
  `parity/images.image_diff` was added for this (1af5c90).

**Evidence** (`$LEAXER_EVIDENCE_DIR/N2/gap-pass-2/`)

- `history-fixup.txt`: the old-to-new hash map. `git diff` of the old and new tips is empty.
  A case-insensitive grep of `git log -p <base>..lane/nodes` for the card-size phrase finds nothing (exit 1), also
  from `main`. The
  loader commit's node-catalog hunk now has the card-free wording.
- `t5-schnell/flux_gate.log`: the gate on dev fp8 e4m3fn and schnell fp8 e4m3fn, with seed 42 and the three prompts.
  All 8 latents that `gap-pass/flux_gate.log` also has match it: the six fp16 T5 renders, plus the dev fox with fp8 and GGUF T5, so the change leaves the
  existing numerics alone. The T5 section again shows the nook outlier at length 256: fp8 has a lowest real-token
  cosine of 0.165.
- `t5-schnell/grid-t5.png` (+ one PNG per T5 render): looked at. In every schnell row, all three encoders follow the
  prompt. Fox: fp16 gives one fox in the snow, fp8 moves the fox and changes its pose, and GGUF Q8_0 adds a second,
  smaller fox behind the first. Sign: "LEAXER" is spelled correctly with all three encoders, with only small
  layout shifts. Nook: the same window, lamp, shelves full of books and sofa with all three encoders. Only the
  objects on the sofa change: framed photos with fp16, books with garbled cover text with fp8, a map pillow and a
  frame with GGUF.

**Finding: image impact of the T5 precision on schnell** (mean abs pixel difference / PSNR against the fp16 T5
image, same seed)

| render | fp8 e4m3fn T5 | GGUF Q8_0 T5 |
|---|---|---|
| dev fox, T5 512 | 2.59 / 32.0 dB | 1.99 / 32.7 dB |
| schnell fox, T5 256 | 10.07 / 19.8 dB | 4.48 / 25.2 dB |
| schnell sign, T5 256 | 7.35 / 20.5 dB | 3.84 / 26.2 dB |
| schnell nook, T5 256 | 15.85 / 18.7 dB | 10.59 / 21.4 dB |

- schnell (4 steps, no guidance) is much more sensitive to T5 precision than dev. Even on prompts with no outlier
  token, fp8 T5 drops the PSNR to about 20 dB, against 32 dB on dev.
- The nook prompt with its fp8 outlier token (`▁of` in "shelves full of books") has the largest difference. It is
  only modestly worse than the fox prompt (18.7 vs 19.8 dB), and the image still contains everything the prompt names.
  The outlier changes details, not prompt adherence. The difference to the other prompts is no larger than the spread
  between prompts that have no outlier.
- GGUF Q8_0 T5 stays closer than fp8 on every prompt. Its schnell fox (a second fox) shows that even Q8_0 can change
  the composition at 4 steps. For schnell, fp16 T5 remains the reference encoder. Whether a memory mode may pick fp8
  T5 for schnell is N6's decision. These numbers give it the cost.

**Deviations**: the history rewrite changed the hash of the coordinator's commit a7401cd (formerly the tokenizer
vocabulary commit). Its content, author and message are unchanged.

**Inbox**: the nodes inbox has no open request for N2. The K3, W4 and K4 entries stay with N4, N6 and N3-N8, as
recorded in the gap pass above. The integration inbox entry for the history fixup is marked DONE by this pass with
an appended note. The coordinator's call came with the package task.

**Open items**

- No comparison against ComfyUI renders (H1/H2). There are still no owner-approved reference renders and no permission
  to generate them, and the resident ComfyUI service must not be touched. This stays open for H1/H2 once references
  exist.

## N3 — sampling library and nodes (2026-12-12)

**Built** (`python/plugins/leaxer-core/src/leaxer_core/sampling/`, on lane/workers merged at 4365563):

- `model_sampling.py`: discrete eps / v / v-ztsnr (`DiscreteSchedule`, moved unchanged from `tools/parity/schedule.py`,
  which is deleted) and flow (`FlowSchedule`, 1000 shifted sigmas at t = (i+1)/1000) with sigma table, index <-> sigma,
  `c_in`, model time, `to_x0` / `from_x0`, `noised`, start scaling; the FLUX time shift moved here from `flux/sampling.py`
  (which imports it); `SamplingSpec` reads a model descriptor's `sampling` block (arch defaults when missing).
- `schedulers.py`: normal, karras, exponential, sgm_uniform, simple, beta; denoise slicing.
- `space.py` + `samplers.py`: euler, euler_ancestral (rectified-flow re-noising on flow), dpmpp_2m, dpmpp_2m_sde,
  dpmpp_sde, dpmpp_3m_sde, ddim (= euler), uni_pc (bh2, order 3) in the general alpha/sigma data-prediction form, exact
  for both spaces; `NoiseSource` (ancestral generator seed + 1, Brownian tree seed). `run_sampler` kept for the N1 gate.
- `guidance.py` (entries batched by shape, averaged by strength / mask / area; CFG on x0; CFG rescale in the native
  prediction space), `models.py` (SDXL UNet and FLUX transformer adapters), `run.py` (one run: sigmas, advanced
  slicing, `ctx.noise` incl. `batch_index`, inpaint blending, previews via `ctx.step_callback`, `ctx.models.use`).
- `nodes.py`: Sampler, SamplerAdvanced, SetFlowShift; manifest regenerated (`python -m leaxer check` ok, two
  pre-existing warnings for the not yet registered opaque types).
- `preview_matrices.json` (plugin root): SDXL 4x3 and FLUX 16x3 + bias, fitted by `tools/fit_preview.py`.
- Tools: `node_harness` (in-process host: the worker's PluginSet, Executor, ValueStore, ModelManager and TaskContext),
  `gate_models` (SDXL / FLUX inputs through the N1 / N2 loaders, dev-only model loaders), `fit_preview`,
  `sampling_gate` + `sampling_gate_flux` + `gate_runner`. leaxer-worker is a dev dependency of the core pack.
- Contract: `node-catalog.md` 4.3 (the descriptor's `sampling` block) and 4.4 (schedulers, samplers, noise, CFG,
  entries, inpaint, advanced, preview matrices) now state the implemented rules.

**Evidence** (`$LEAXER_EVIDENCE_DIR/N3/`; every image below was looked at):

- `sampling_gate.log`: the whole gate run (804 s, peak 13.8 GiB). Key results:
  - Node path = gate paths bit for bit on the same modules: SDXL eps and v-ztsnr euler/normal, dpmpp_2m/karras,
    dpmpp_2m_sde/karras give the N1 hashes (87ce0b9b…, d8e0e7ae…, 073e6542…; 4f3778c6…, 83b6aff2…, 93d69d99…, the
    same values as in `N1/sdxl_gate.log`); FLUX schnell euler/simple 4 steps = 08b12602ebe021d5 and dev euler/simple
    20 steps = bf28ba040d3f2142, the hashes in N2's gate logs.
  - Noise: `ctx.noise` batch hash identical on the CPU and after the move to CUDA (add80bd4…), item 2 drawn alone
    equals the batch slice (09d7debf…), FLUX latent noise identical on both devices.
  - Cache-off re-runs (fresh node calls) identical for euler, dpmpp_2m, uni_pc and dpmpp_2m_sde (SDXL, both models) and
    euler, uni_pc, dpmpp_2m (schnell); runs with previews on give the same latents as without.
  - SamplerAdvanced 0->14 (leftover) + 14->28 (no noise) equals one Sampler bit for bit with euler on both SDXL models,
    and 0->2 + 2->4 on schnell; dpmpp_2m differs (RMS 0.10 / 0.17) because the multistep history restarts at the cut.
  - Inpaint: latent change in the unmasked half is exactly 0 on both SDXL models.
  - Flow `simple` equals the reference grid linspace(1, 0) shifted (max diff 0 at 4 steps schnell and 20 steps dev).
- `grid-eps.png`, `grid-vpred-ztsnr.png`, `grid-flux-schnell.png` (8 samplers x 6 schedulers each, seed fixed;
  512 px PNG per cell next to them), `grid-flux-schnell-euler.png` (the required euler / euler_ancestral x simple, beta,
  normal at 384 px). All clean except the cells listed under findings.
- `previews-*.png`: preview frames (from the worker's Preview messages, shipped matrices) next to the VAE decode:
  SDXL eps and v-ztsnr dpmpp_2m/karras (28 frames), schnell euler/simple and euler_ancestral/beta (4 frames).
- `chained-eps.png`, `chained-vpred-ztsnr.png`: first half with leftover noise, chained result, one run.
- `features-eps.png`, `features-vpred-ztsnr.png`: CFG rescale 0 / 0.5 / 0.7 (visible on v-ztsnr), second prompt,
  both prompts as two averaged entries, base, img2img denoise 0.5, inpaint of the right half.
- `flux-dev-shift.png`: dev without SetFlowShift, SetFlowShift dynamic 0.5/1.15 (same latent as the default), fixed
  mu 0.5 and 2.0 (descriptor key kept).
- `fit_preview.log`, `preview-fit-sdxl.png`, `preview-fit-flux1.png`: RMSE (0..1) fitted / held out: SDXL 0.065 /
  0.052, FLUX 0.047 / 0.036; sheets show decode vs preview per render (SDXL previews are less saturated, FLUX close).
- `worker-load.txt`: `run_node` starts the real worker (CPU), which loads leaxer.core with the three nodes and
  fails the empty Sampler call cleanly with `invalid_input`.
- `gaussian-convergence.txt` (+ the scratch script `gaussian-convergence.py`, not committed): every sampler on an
  analytic Gaussian denoiser in the eps, v-ztsnr and flow spaces; all converge to the data std (0.5) at 400 steps.

**Findings**

- dpmpp_3m_sde with `normal` breaks on both SDXL models and on schnell, dpmpp_2m_sde with `normal` on schnell is
  noisy: `normal` ends with sigma_min then 0 (eps at 28 steps 0.284, 0.191, 0.029, 0; schnell at 4 steps 0.334, 0.001, 0), a log-SNR step many times
  the previous ones, and the 2nd / 3rd-order extrapolation amplifies the history. The Gaussian check reproduces it at
  20 steps and converges at 400, so the formulas are consistent (they follow k-diffusion); inference: tools using the
  same normal schedule and 3M SDE formulas show the same.
- On the v-ztsnr checkpoint, uni_pc and dpmpp_3m_sde with `karras` and `exponential` (schedules that spend many steps
  at sigma in the thousands) render wrong colours or collapse; dpmpp_2m and the first-order samplers are fine there.
  Not checked against another tool (no ComfyUI comparison, H2).
- The first SDXL preview frame (x0 at sigma_max) is nearly white; later frames track the render.

**Deviations**

- The node evidence runs through the worker's executor in-process (`tools/node_harness`), not over the protocol with
  `run_node`: there are no loader or text-encoder nodes yet (N4, N6), so model handles and conditioning are placed
  in the worker's value store the way earlier nodes' outputs would be. `worker-load.txt` shows the protocol path loads
  the plugin. N4's hires-fix chain is the first `run_node` chain.
- The gate registers dev-only model loaders (`leaxer_core.gate.sdxl_unet`, `leaxer_core.gate.flux_transformer`); N4 and
  N6 register the real ones. The descriptor's `sampling` block and "module = the network" are the contract they must
  follow (node-catalog 4.3).
- Inpaint blends at every model call (input and x0) plus once at the end rather than only "after each step"; the
  contract text was updated to say so. `area` weights a rectangle over the whole latent (the model sees the whole
  latent, no crop).
- Not exercised on a real model: plain v-prediction without ztsnr (no such local file), masked / area entries,
  `batch_index` noise and batches > 1.

**Inbox**: the K3 (VAE encoder rule) and W4 (model manager) entries stay with N4 / N6. K4's manifest fields for the
sampling nodes are in place (`resources.models: [model]`, `chain: true` on Sampler and SamplerAdvanced, no lazy ports);
`compile_demo --plugins` was not run (lane/core is not merged into lane/nodes in N3). Notes appended under those entries.

**Open items**: the findings above for H2; compile_demo against the generated manifest once lane/core is merged.

## N3 — gap pass (2026-12-12)

**Built**

- `uni_pc` is now UniPC-bh1 (B(h) = -h) by default, bh2 kept as `variant="bh2"` in the library; a final sigma of 0 is
  solved as 1e-3 with the result divided by its alpha, and the schedule is built one step longer with the second-to-last
  sigma dropped (`DISCARD_PENULTIMATE` in `samplers.py`, `make_sigmas(discard_penultimate=...)`, used by `run.py`).
  This is the algorithm ComfyUI runs as `uni_pc`, so the KSampler alias (sampler_name passed through) now keeps its
  meaning; names outside the eight stay invalid choices (2f0ed84).
- SetFlowShift declares `models: [model]` (K4: every port that carries a model); the earlier N3 note claimed this
  while the manifest had only `device: cpu` (8de2b57).
- lane/workers merged again (7c1ede7, W5); leaxer.core manifest rebuilt with the zero-keeping SDK: min 0 is back on
  cfg, denoise, cfg_rescale, start_step and end_step (8de2b57). leaxer.detect rebuilt: unchanged (declares no nodes yet).
- node-catalog 4.4: uni_pc text, the agreement with ComfyUI's sampler code, and the pairs that render badly by
  construction (792dd9f).

**Evidence** (`$LEAXER_EVIDENCE_DIR/N3/gap-pass/` and `gap-pass2/`; scratch scripts copied to `gap-pass/scripts/`,
not committed; ComfyUI's read-only sources imported in-process with stubs for unrelated modules; every image looked at):

- `diff_analytic.log` (CPU): Leaxer's samplers vs ComfyUI's functions on an analytic Gaussian denoiser with the same
  sigmas and noise source. eps and v-ztsnr, 28 steps: euler, euler_ancestral, ddim 0; dpmpp_2m, dpmpp_2m_sde,
  dpmpp_3m_sde <= 8e-16; dpmpp_sde ~5e-8; uni_pc (now bh1 + discard) <= 3e-5 (ComfyUI computes it in float32). Schedules
  vs `KSampler.calculate_sigmas`, incl. the uni_pc drop: identical lengths, <= 1e-6 relative on eps and v-ztsnr. Flow:
  euler/ddim/euler_ancestral equal; the multistep and SDE samplers differ (1e-4 .. 4e-1) because Leaxer's general
  alpha/sigma form is exact for flow and ComfyUI's is the sigma-space form, and schnell schedules differ (Leaxer no
  shift as BFL, ComfyUI shift 1.0 on a 10000-entry table) — documented, by design.
- `diff_replay.log` (GPU, both SDXL checkpoints and schnell): Leaxer's Sampler node runs live and records every
  denoiser call; ComfyUI's sampler then runs on the same sigmas and noise with the recorded x0. SDXL: every call's input
  matches Leaxer's within 3.2e-7 relative (uni_pc 5.5e-6) for dpmpp_3m_sde/normal, karras, exponential, dpmpp_2m/karras
  and uni_pc x 6 schedulers; final latents identical (uni_pc within 1.9e-5). Leaxer latent hashes equal the N3 grid's
  for the unchanged cells (5f56aa48…, 1c8660fb…, e188bd43…, 6d3ec6ef…, d8e0e7ae…, 83b6aff2…). Perturb: a 1e-6 change of
  the initial latent moves Leaxer's own final latent by 2.7e-2 .. 7.6e-1 RMS: that, not the formulas, is why two live
  runs (`diff_models.log`) differ by 3e-2 .. 7e-1. schnell: inputs differ 0.6-10 % (flow formulas, by design), euler/simple
  identical (08b12602…, the N2 hash).
- `diff_models.log`, `diff-eps.png`, `diff-vpred-ztsnr.png`, `diff-flux-schnell.png`, per-cell `*-leaxer.png` /
  `*-reference.png`: the same node run twice on the real models, once with ComfyUI's sampler function swapped in (same
  denoiser, sigmas, initial / Brownian noise). The broken cells look the same with ComfyUI's code: dpmpp_3m_sde/normal
  (confetti noise) on eps, v-ztsnr and schnell, dpmpp_2m_sde/normal noisy on schnell (also with ComfyUI's own schnell
  sigmas), dpmpp_3m_sde/karras green blob and /exponential magenta on v-ztsnr.
- `grid-uni_pc.png`: uni_pc (bh1 + discard) x 6 schedulers on eps, v-ztsnr and schnell, all coherent; on v-ztsnr karras
  and exponential no longer collapse (exponential keeps a blue tint in the hair ends and a washed background, the same
  in ComfyUI's code, see `diff-vpred-ztsnr.png`).
- `gap-pass2/compile_demo_plugins.log`: compile_demo built from an export of lane/core fb297c2 with CARGO_TARGET_DIR in
  the scratch dir and run with `--plugins` on an export of this branch's python/plugins at 8de2b57. Sampler,
  SamplerAdvanced and SetFlowShift come from the registry, the rest of leaxer.core / leaxer.detect from the lane/core
  fixtures; every demo graph compiles, the only errors are the demo's deliberate negative cases; SetFlowShift resolves
  to Cpu with its model handles, the samplers to Gpu, chain.

**Findings (explanation of the broken cells)**: dpmpp_3m_sde, dpmpp_2m_sde and the normal scheduler match ComfyUI's code
formula for formula (analytic check, replay inputs within 3e-7); the cells render the same with ComfyUI's code and the
same denoiser. Cause: `normal` ends with sigma_min then 0, a log-SNR step many times the previous ones, which the 2nd /
3rd-order SDE extrapolation amplifies; on v-ztsnr, karras and exponential spend many steps at sigma in the thousands.
They stay selectable (imported graphs keep working); node-catalog 4.4 lists them. The earlier v-ztsnr uni_pc collapse
came from the bh2 variant without the sigma drop; with ComfyUI's algorithm the cells are coherent.

**Deviations**: none new. The flow-model differences from ComfyUI's code are deliberate (exact flow formulas, BFL
schnell schedule) and now stated in the contract.

**Inbox**: K4 gap pass DONE (compile_demo --plugins run, the earlier "lane/core not merged" reason withdrawn as
invalid); W5 DONE (manifests rebuilt); the SetFlowShift note corrected by adding the model port. Request for the
`_drop_empty` zero bug appended to the workers inbox for the record (already fixed there by 6ac93e9). K3 and W4 entries
remain for N4 / N6.

**Open items**: none for N3.



## N3 gap pass 3 (2026-12-12): uni_pc with a non-zero final sigma

**Gap**: since 2f0ed84, `sample_uni_pc` divided its result by alpha on every run, so on flow models a run whose
last sigma is not 0 (SamplerAdvanced with `return_leftover_noise`, an end_step split meant for chaining) returned
the latent scaled by 1/(1 - sigma_end), and the next sampler started from a wrong latent.

**Built**:
- `sampling/samplers.py`: the division by alpha applies only when the original last sigma was 0 (replaced by
  `UNI_PC_FINAL_SIGMA`); otherwise the predictor result at the final sigma is returned unscaled, as before 2f0ed84.
- `tools/sampler_oracle.py` (CPU, no model files): an oracle denoiser (returns the true x0) through euler, ddim,
  dpmpp_2m and uni_pc on ve and flow, for a non-zero final sigma, a final sigma of 0 and a SamplerAdvanced chain
  built with the node's own `sliced_sigmas` (0->4 with leftover noise, then 4->8); every result must lie on the
  noising path alpha * x0 + sigma * eps (uni_pc to 0: the 1e-3 solve divided by its alpha).
- `sampling_gate --only schnell-chain` (`schnell_chain_section`): FLUX schnell euler and uni_pc, SamplerAdvanced
  0->2 with leftover noise + 2->4 with no noise added, against one 4-step run.
- node-catalog 4.4: states that a non-zero final sigma is returned unscaled. Manifest regenerated (code hash only).

**Evidence** (`N3/gap-pass3/`):
- `sampler_oracle_before_fix.log`: the check on the code at 120ee72 (before the fix): flow, sigmas linspace(1, 0.5, 9):
  uni_pc rel err 1.00, norm ratio 1.9999; flow chain first half (sigma 0.556): uni_pc norm ratio 2.25 = 1/(1 - 0.556),
  second half then off by 1.6e-3. (That run used one tolerance of 1e-5 for both spaces, so it also flags
  dpmpp_2m on flow at 7e-5; see the note below.)
- `sampler_oracle.log`: after the fix every case is on the noising path: uni_pc on flow to sigma 0.5 rel err 7e-5
  (the same as dpmpp_2m), flow chain first half 7.8e-5, chained result 1e-7; every ve case <= 5e-11.
- `schnell_chain.log`, `chained-flux-schnell.png`: after the fix, the uni_pc first half has latent std 0.864
  (euler 0.842) and the chained result is a clean fox close to the one-run image (RMS 0.092; it does not match exactly
  because the multistep history restarts at the split). euler chained = one run exactly (same hash).
- `before-fix/schnell_chain.log`, `before-fix/chained-flux-schnell.png`: the same run on the code before the fix:
  uni_pc first half std 2.160 (= 0.864 / (1 - 0.6)); the chained image stays covered in heavy colour noise
  (RMS 1.18 against the one run).

**Note (not changed)**: on flow, a first sigma of 1 evaluates lambda with alpha clamped to `FLOW_ALPHA_FLOOR` (1e-4,
documented in 4.4), which moves the first multistep step by up to that fraction. With an oracle this shows as about 7e-5
relative at a non-zero final sigma for dpmpp_2m and uni_pc, and goes away when the run ends at 0. The oracle check
allows 2 * FLOW_ALPHA_FLOOR on flow; the scale bug showed as an error of order 1.

**Inbox**: K6 (regenerate the leaxer.core manifest after the SDK port-value fix): DONE. 8de2b57 already rebuilt it;
build-manifest now gives the committed manifest_hash 763a58e175eb, and this pass commits the new code hash.

**Deviations**: none. **Open items**: none for N3.


## N4 — SDXL loaders, conditioning, latents (2026-12-12)

**Built** (`python/plugins/leaxer-core/src/leaxer_core/`):

- `sdxl/`: `descriptors` (keys, sampling block, sizes, `derive` for descriptor-only changes), `loaders` (registered model
  loaders `leaxer_core.sdxl_unet`, `sdxl_clip` with both CLIP towers as one `SdxlTextEncoders` entry, `kl_vae`; each reads only its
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

**Evidence** (`$LEAXER_EVIDENCE_DIR/N4/`):

- `hires-chain-eps.transcript.txt`, `hires-chain-vpred.transcript.txt`, `hires-{eps,vpred-ztsnr}-{base,final}_00001.png`: the hires-fix chain through
  `python -m leaxer_worker.run_node --chain` (a real worker process): LoadCheckpoint -> two TextEncodeSDXL -> EmptyLatent 768 -> Sampler 24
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

**Built** (`python/plugins/leaxer-core/src/leaxer_core/loras/`, `tools/`):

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

**Evidence** (`$LEAXER_EVIDENCE_DIR/N5/`; all looked at):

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

**Built** (`leaxer_core/flux/`, `loading/memory.py`, `tools/flux_*`):

- Nodes: LoadDiffusionModel (bf16 / fp8 / GGUF, `weight_dtype`, `quantize: nf4`, per-model `memory_mode`), LoadFluxTextEncoders (CLIP-L + T5-XXL as one
  manager entry with towers `clip_l` and `t5`; `t5_dtype`; `device auto|gpu|cpu`), TextEncodeFlux (`max_length` auto / 256 / 512; auto is resolved by the
  compiler from the sampler's model: 512 dev, 256 schnell; runs through `loras.engine.use_model` so FLUX text-encoder LoRA adapters apply; encodings
  cached), FluxGuidance. Manifest regenerated (34 nodes), which also clears the stale-hash request from K6.
- `loading/quant.retype_linears` (`storage=` on the transformer and T5 loaders), `flux/nf4.py` (block linears to bitsandbytes NF4 one layer at a time on
  the accelerator, module returned on the host; descriptor bytes estimate 5.77 GiB vs 5.80 resident), `loading/memory.py` (per-model memory override
  around a use, make_room, encoder placement, pinned-memory release), `NodeHost.set_vram_budget` to emulate smaller cards.
- Gate: `python -m leaxer_core.tools.flux_nodes_gate --flux-dir <dir> --out <dir> [--only dev,schnell,img2img,inpaint,nf4,memory]`, under the GPU lock;
  `flux_rig` (node-by-node graph with per-stage peak VRAM), `flux_memory` (scenarios; refuses to start a scenario with under 16 GiB of RAM available).
- EmptyLatent FLUX presets, pack/unpack with ids, img2img and SetLatentNoiseMask inpaint were already in the sampler / latent nodes (N3, N4); N6 drives them.

**Evidence** (`$LEAXER_EVIDENCE_DIR/N6/`, all looked at):

- `dev-grid.png`, `dev-fox.png`, `dev-sign.png`, `gate-dev_schnell.log`: dev fp8, 20 steps euler / simple, guidance 3.5; the neon sign reads LEAXER; the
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
