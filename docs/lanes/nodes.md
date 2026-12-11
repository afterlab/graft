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
  it with N1's two CLIP files in 6211e98 (see the N2 gap pass). Original text: two vocabulary entries match the commit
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
  from there (f8ec53b). N3 and N4 extend these modules instead of moving them again.
- One prefix helper. `loading/state_dict.py` gains `strip_prefixes` (every key, first matching prefix removed) and
  `select_prefix` (only the keys under the first prefix present). Both are built on `split_by_prefix`, which now
  passes any value type through. The loops in `flux/ae.py`, `flux/t5.py` `read_t5_state`, `flux/text.py`
  `load_clip_l` and `flux/transformer.py` `strip_prefix` are removed, and `convert_flux` uses the shared helper
  (7a20e4c).
- `tools/t5_report.py` labels each job `prompt N, length L`, where N counts distinct prompts. The gate log therefore
  shows prompts 1-3 at 256 and 512, not "prompt 1-6". The lowest real-token cosine also names its token position
  and text (e414d7a).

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
- Image impact is not measured. Length 256 is schnell's length, and the gate renders schnell with fp16 T5. The fp8
  and Q8_0 T5 renders in `grid-t5.png` are dev at length 512. An fp8-T5 schnell render of this prompt is left to N6,
  which owns the encoder memory modes.

**Deviations**: `sampling/samplers.py` and `conditioning/prompt.py` exist before N3 and N4. They are the N1 gate's
numerics, moved without changes, and N3/N4 build on them.

**Inbox**

- The integration inbox has the coordinator's DONE for the tokenizer requests. The three files are in 6211e98, the
  coordinator's commit, and are unmodified.
- In the nodes inbox, K3's VAE rule (an AE without quant convs gets the `encoder` capability from `encoder.*`) agrees
  with `loading/vae.py`. The gate prints `encoder capability True` for the FLUX AE. N2 needs no change, and the entry
  is left for N4. W4 (model manager, for N6) and K4 (manifests, for N3-N8) do not concern the standalone N2 gate and
  are left for their packages.
- Sent to integration: commit 4462cd4 adds a card-size detail to `docs/contracts/node-catalog.md`, which ea0fc79
  removed again. It is still in the branch history. Request: squash ea0fc79 into 4462cd4 before landing, as the
  coordinator decides. This pass did not rewrite history, because rewriting would also rehash the coordinator's
  6211e98 and every later commit.

**Open items**

- The history fixup of 4462cd4/ea0fc79 is waiting for the coordinator, who has the request in the integration inbox.
- There is still no comparison against ComfyUI renders (H1/H2), because no owner-approved references were supplied.
