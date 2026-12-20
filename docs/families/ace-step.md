# ACE-Step 1.5

Arch ids `ace_step` (the DiT, VAE and text encoder) and `ace_step_lm` (the 5 Hz language model). Code:
`python/plugins/graft-music/src/graft_music/ace_step`; sources and licences in `ace_step/configs/SOURCE.md` (MIT /
Apache-2.0). Example: `python/plugins/graft-music/examples/ace-step-text2music-repaint-extract.graft`; template:
`assets/templates/ace-step-song.graft`.

## Files

| File (published name) | Kind / arch | Loader node |
|---|---|---|
| `acestep-v15-turbo/model.safetensors`, `acestep_v1.5_turbo.safetensors` (2B, bf16) | `diffusion_model` / `ace_step` | Load ACE-Step 1.5 model |
| `acestep-v15-base`, `acestep-v15-sft`, `acestep_v1.5_base.safetensors` | `diffusion_model` / `ace_step` | Load ACE-Step 1.5 model |
| XL turbo / base / sft (4B: 2560-wide decoder over a 2048-wide encoder) | `diffusion_model` / `ace_step` | Load ACE-Step 1.5 model |
| `vae/diffusion_pytorch_model.safetensors`, `ace_1.5_vae.safetensors` | `vae` / `ace_step` | Load ACE-Step VAE or Load VAE |
| `Qwen3-Embedding-0.6B` folder (weights and `tokenizer.json`) | `text_encoder` / `ace_step` | Load ACE-Step text encoder |
| `acestep-5Hz-lm-0.6B` / `1.7B` / `4B` folders | `llm` / `ace_step_lm` | Load ACE-Step language model |

- The variant (turbo, base, sft) comes from the `config.json` beside the DiT file, else its name, else turbo; the
  variant input overrides it. A `silence_latent.pt` beside the file is used (it is in the turbo folder); without it
  the silence latent is the VAE's posterior mean of digital silence.
- The Comfy-Org single-file text encoder has no tokenizer; use the Qwen3-Embedding-0.6B folder.

## Nodes

- **ACE-Step generate**: tasks text2music, cover, repaint, lego, extract and complete (the last three are trained into
  base and sft). Caption, lyrics, BPM (30 to 300), key, time signature, language and duration (10 to 600 s) build the
  upstream prompts; a source audio drives cover, repaint and the track tasks; a reference audio sets the timbre (30 s
  taken from its front, middle and back); 5 Hz audio codes make text2music a cover of them.
  - Turbo: 8 steps (at most 20), shift 3, no guidance, DCW on. Base and sft: guidance 7 with APG (or ADG / CFG),
    32 or 50 steps, shift 3 in upstream's UI.
  - Repaint: start and end in seconds (negative start and an end past the source extend it); modes balanced (strength),
    conservative and aggressive set the source injection, the latent crossfade and the waveform splice, as upstream.
  - Cover: strength is the share of steps that follow the source before switching to the plain text2music condition;
    cover noise starts from the noised source.
  - Noise: `graft` (CPU noise, the same on any GPU) or `upstream` (the generator ACE-Step's own pipeline uses per item).
- **ACE-Step plan and audio codes**: the LM writes the plan (BPM, key, time signature, duration, language, caption) for
  what is not set, then 5 codes per second with CFG 2, temperature 0.85 and top-p 0.9.
- **ACE-Step audio to codes**: a clip's codes through the DiT's FSQ tokenizer.
- **Build music caption** and **Format lyrics** (any music model): the structured caption form to the model's caption and
  metas, and section-tagged lyrics in the model's layout.
- **Detect BPM**, **Time stretch** (WSOLA, pitch kept) and **Join on beats** (cut at a bar or beat, crossfade in beats).

## Checks

`python -m graft_core_dev.check_family ace_step` (tiny files, chains, dry loads of the published headers) and
`dev/graft_music_dev/families/ace_step_oracle.py` (the tiny network and both samplers against the official code on
CPU: encoder, FSQ, DiT and every sampler path equal to about 1e-6).

Watermark: none upstream, none added.

## Checked with the real files

Turbo (8 steps), base (extract) and the 5 Hz language model, on a 24 GB card, offline:

- A 30 s song, a 10 to 20 s repaint of it and a vocals extract take 12.7 s in one run (peak 15.8 GB on the card). The float32 port matches the official
  pipeline's latents to a maximum difference of 5.3e-4; in bfloat16 both are at bfloat16 noise level.
- Repaint keeps 0 to 10 s and 20 to 30 s sample-exact (only a 25 ms ramp at each join differs), with no step at the joins.
- The XL models (4B, width 2560 over an encoder of 2048) were only loaded dry from their headers; they were not run.
- The 30 s song ends at about 25 s and leaves silence to 30 s: the model's own ending (the official pipeline makes the same latents).

## Measured for 0.1.0

 What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 8 GB |
|---|---|---|---|---|
| [ACE-Step 1.5 song](../../assets/templates/ace-step-song.graft) | 30.0 s of sound | 3.2 s (0.2 s) | – | 8.5 s, 5.3 GB |
| [ACE-Step 1.5 text to music, repaint and extract vocals](../../python/plugins/graft-music/examples/ace-step-text2music-repaint-extract.graft) | 30.0 s of sound | 6.5 s (1.4 s) | 11.9 GB | – |
