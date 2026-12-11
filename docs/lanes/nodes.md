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
