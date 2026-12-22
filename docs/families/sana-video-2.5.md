# SANA-Video 2.5

NVIDIA's SANA-Video 2.5: video with synchronised 32 kHz stereo sound, speech and music from one prompt, 5 to 15 s at 768p. A 14.3B video
stream (40 layers of 4096, three linear-attention layers to one softmax layer, Attention Residuals over blocks of 8) and a 2.6B audio
stream (40 layers of 1408, 22 heads) run in pairs; in every pair a cross-attention in physical time (rotary positions in seconds, a gate per
head) lets each stream read the other. Prompts are read by SANA's own Qwen3-VL-4B-Instruct. The video latent is the LTX-2.5 VAE's, the sound
latent the MiniMax H3 audio VAE's. Pack `graft-ltx` (family `sana_video25`); sampling, Split / Join and decoding run on the core nodes. The
code is adapted from NVlabs/Sana (Apache-2.0); [SOURCE.md](../../python/plugins/graft-ltx/src/graft_ltx/sana25/SOURCE.md) lists what came
from where.

**Licence.** The two sources disagree, and Graft labels the files with the stricter reading. NVIDIA's model card says Apache 2.0 for both
the base and the few-step model; NVlabs' own docs (`docs/sana_video25.md` in NVlabs/Sana) say the few-step model, distilled with MiniMax H3,
and the H3 audio VAE are under the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3)<sup>R</sup> (not for the
EU, the UK, South Korea or the US; permission needed above 20 million USD yearly revenue), and the ComfyUI repack's card says the same.
So the few-step files (NVIDIA's bf16 file and the int8 repack) carry the H3 licence in Graft's download question, and the base file Apache
2.0. Read both before you use the model for work. None of the files are gated.

## Files

| Role | Where | Notes |
|---|---|---|
| Transformer | `diffusion_models/` | the release's single file, read by its header: NVIDIA's `SANA_Video_2.5_fewstep` and `SANA_Video_2.5` (bf16, 33.9 GB each) or a ComfyUI repack in the comfy_quant layouts Graft reads (`sana_video_2.5_fewstep_yebisu_int8`, 17.3 GB, the default; fp8, mxfp8, nvfp4 and the w*a8 mixes load too, as stored). Few-step and base are told apart by the few-step model's time-gap embedders; the file's metadata and name are checked against that, and a disagreement is a warning. A file with a `model.diffusion_model.` prefix, a diffusers layout or a SANA-Video 2.0 transformer is refused with a sentence |
| Text encoder | `text_encoders/` | SANA's Qwen3-VL-4B-Instruct as released: its Hugging Face folder (two safetensors shards, tokenizer and config, 8.9 GB in bf16), read by **Load SANA-Video 2.5 text encoder**; stored as fp8 on the card (about 4.8 GB) and unloaded after the prompt in the template. A single-file Qwen3-VL-4B goes through Load text encoder with `family: sana_video25` |
| Video VAE | `vae/` | the LTX-2.5 convolutional video VAE (`ltx-2.5-video-vae-conv`, the one LTX-2.5 uses): Load VAE with `family: sana_video25`; it decodes in chunks of frames and drops the last frame, as the release does (121 latent-decoded frames, 120 shown) |
| Audio VAE | `vae/` | the MiniMax H3 audio VAE (`minimax_h3_audio_vae_fp32`, H3's own file): Load VAE with `family: sana_video25` and dtype fp32; 64 latent channels (left and right packed as the H3 VAE expects), 40 latents a second, 32 kHz stereo out |

## Nodes

- **Load SANA-Video 2.5 model** (`LoadSanaVideo25Model`): the transformer; its `variant` output says few-step or base. The base model gets
  its two-part guidance on the Sampler from the loader.
- **Load SANA-Video 2.5 text encoder** (`LoadSanaVideo25TextEncoder`): the release's text-encoder folder.
- **Text encode (SANA-Video 2.5)** (`TextEncodeSanaVideo25`): the release's chat template, hidden states 6, 12, 18, 24, 30 and 36
  concatenated (15360 features a token), at most 1024 tokens (a longer prompt is refused with a sentence). Plain text becomes the
  description section; `<d>[English] ...</d>` around speech is kept as written (the release's tokenizer has no tokens of its own for it).
- **Empty SANA-Video latent** (`EmptySanaVideo25Latent`): width and height in multiples of 32 (1344x768 or 768x1344 as released), 1 to
  15 seconds (seconds x 24 + 1 frames, 8n+1), and 40 audio latents a second; one joint latent for the core Split / Join audio-video
  latent nodes.
- **SANA-Video prompt** (`SanaVideoPrompt`): writes the three sections (`integrated_multimodal_description`, `overall_soundscape`,
  `non_diegetic_music`) from shots, speakers, spoken lines, a soundscape and music, with the shot cuts at even times.
- **Write SANA-Video prompt** (`WriteSanaVideoPrompt`): turns a short idea into the three sections with an instruct model from Load LLM
  and the release's rewriter instruction and example (the release uses Qwen3-4B-Instruct-2507); without a model it stops with a sentence.
  A prompt already in the three sections is only tidied.
- **Sampler**, **Split audio-video latent**, **VAE decode**, **VAE decode audio**, **Video from frames** are the shared nodes.

## Defaults

| Variant | Steps | Sampler / scheduler | CFG |
|---|---|---|---|
| few-step | 8 (or 4) | `lcm` (the release's x0 re-noising update) on `sana_video25_fewstep`: the saved video sigmas, the audio on the shared clock (an inverse video shift from the token count, then audio shift 2) | 1, one pass a step |
| base | 30 | `flow_renoise` (stochastic, eta 0.6) on `uniform` at shifts 12 (video) and 3 (audio) | the Sampler's cfg 6 for the video (3 above sigma 0.85, none below 0.5), rescaled at 0.7; the audio at 7 while its sigma is at least 0.3; one unconditional pass on the empty prompt serves both |

## Workflows

Template: **SANA-Video 2.5 text to video with sound** (5 s, 8 steps, the fire dancer prompt of the repack's card). Examples:
`sana-video-2.5-4-step`, `sana-video-2.5-dialogue` (the release card's restaurant kitchen, 10 s, two speakers) and
`sana-video-2.5-base` (the base model as released).

## What ran

On a 24 GB card, with the int8 few-step repack, the text encoder in fp8 and unloaded after the prompt, 8 steps at 1344x768 and 24 fps:

| Clip | Transformer | Peak memory of the sampler |
|---|---|---|
| 5 s (the template) | whole on the card | 20.8 GB |
| 10 s (the dialogue example) | streamed, 28 of 40 layers on the card | 20.9 GB |
| 15 s | streamed, 15 of 40 layers on the card | 19.6 GB |

The 5 s fire dancer of the repack's card (seed 42) shows the same courtyard, the dancer and the ring of fire as the repack's
published bf16 and int8 clips, with the crackle of fire under it; the noise generator differs, so the frames do not match pixel for
pixel. Whisper reads the 10 s kitchen dialogue back as the two lines of the prompt ("almost there" heard as "analyst there"). The base
model, the Write SANA-Video prompt node with a real instruct model, and the fp8, mxfp8, nvfp4 and w*a8 repacks were not run.

## Limits

- The licence of the few-step files is the H3 one (see above): it leaves out some regions.
- Short prompts are out of the training distribution: write the three sections, with the prompt node or Write SANA-Video prompt.
- When the transformer streams (sequential offload), its audio layers stay on the card with the rest: each runs inside the call of the
  video layer of its depth.
- The base file is declared and checked by its header; the runs above used the int8 few-step repack.
