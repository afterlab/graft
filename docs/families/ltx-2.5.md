# LTX-2.5

Lightricks' 22B audio-video model: one transformer makes the picture and its sound together (a video stream and an audio
stream joined by cross attention), conditioned on the Gemma 4 12B text encoder. Pack `graft-ltx` (family `ltx2`);
sampling, LoRA and decoding run on the core nodes. The model code is a port of diffusers and the Lightricks reference code
(Apache-2.0; `python/plugins/graft-ltx/src/graft_ltx/SOURCE.md`). The full reference is the
[pack README](../../python/plugins/graft-ltx/README.md).

## Files

| Role | Where | Notes |
|---|---|---|
| Transformer, distilled or dev (22B) | `diffusion_models/` | GGUF (kept quantised), fp8 or bf16 single file; the two text connectors are inside. LTX-2.3 files share the layout |
| Text encoder | `text_encoders/` | Gemma 4 12B with the LTX projection, bf16 (26 GB) or the int8 layout |
| Video VAE | `vae/` | convolutional decoder, or the diffusion decoder (DiffVAE: sharper, slower); 128-channel latents, 32x in space, 8x in time |
| Audio VAE | `vae/` | one file with the vocoder and the bandwidth extension; 48 kHz stereo out, always fp32 |
| Latent upscalers | `latent_upscale_models/` | spatial x2 and temporal x2 |
| IC-LoRAs, LoRAs | `loras/` | Load LoRA on the model; an IC-LoRA's `reference_downscale_factor` sets the size of its control video |

## Nodes

Load LTX-2.5 model, Load LTX-2.5 text encoder, Text encode (LTX-2.5), Empty LTX-2.5 latent, LTX frame guides (keyframes,
control and reference videos from the core Frame guide nodes), LTX latent upscale, LTX guidance (STG and modality guidance
for dev), LTX duration from the prompt and the DFR nodes (LTX DFR pass, upscale, temporal refine, trim). The core nodes do
the rest: Sampler, Split / Join audio-video latent, Audio-video part sampling, Load LoRA, Custom sigmas, Load VAE, VAE
decode, VAE decode audio.

## Defaults

| Variant | Steps | CFG | Sigmas |
|---|---|---|---|
| distilled | 8 | 1 | the 8 saved sigmas; stage 2 of a two-stage run on 0.909375, 0.725, 0.421875 |
| dev | about 30 | 3 (STG 1, modality 3, audio CFG 7 with LTX guidance) | shift from the token count |

Sizes are multiples of 32, lengths 8n+1 frames (49 and 121 in the examples), 24 fps; audio has 25 latents per second.
Single pictures given as guides are re-compressed at H.264 CRF 18 first, as the model was trained. That needs an ffmpeg with
libx264: without one the node stops and says so, and `crf` 0 uses the pictures as they are.

## Workflows

Examples: `ltx-2.5-t2v-distilled` (text to video with sound), `ltx-2.5-i2v-two-stage` (image to video, then the spatial
upscaler and a refining stage), `ltx-2.5-ic-lora-control` (an IC-LoRA following a control video), `ltx-2.5-audio-to-video`
and `ltx-2.5-video-to-audio` (one part kept at denoise 0 while the other is generated), `ltx-2.5-dfr` (the DFR keyframe
canvas). Templates: LTX-2.5 text to video with sound, LTX-2.5 video to video.

## Limits on a 24 GB card

- The transformer fits as GGUF Q4 (about 14 GB) or fp8; bf16 (about 44 GB) runs only with the memory modes streaming it.
- The bf16 text encoder (26 GB) does not fit beside the transformer: Load LTX-2.5 text encoder streams it block by block
  from the memory-mapped file (`device` stream), or stores it as fp8 on the card (about 13 GB) and unloads it after the prompt.
- The examples take the convolutional video decoder when both are installed: it is about ten times as fast and steadier from
  frame to frame. The diffusion decoder (choose its file on Load VAE) draws cleaner edges, but every fourth frame is a
  little softer than the others, in the reference implementation too.
- The diffusion decoder takes about 8 GB for 49 frames of 768x512, and runs in overlapping tiles when a clip does not fit. The
  convolutional one and the encoder work in chunks of frames sized by the free VRAM, with the same result as in one pass.
- Not in the pack: the long multi-prompt mode and LTX-2.0 text conditioning.

## Licence and watermark

The code is Apache-2.0. The weights are under the LTX-2.x Community License that comes with them; Graft never bundles them. The LTX-2 pipelines this pack follows apply no audio or video watermark by default,
so Graft adds none.

## Measured for 0.1.0

The distilled transformer as Q4 GGUF, the text encoder in bf16 (26 GB, streamed). What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB |
|---|---|---|---|---|
| [LTX-2.5 text to video with sound](../../assets/templates/ltx-2.5-text-to-video.graft) | 768x512, 121 frames | 34 s (20 s)\* | 15.6 GB | 31 s, 11.2 GB, 35 dB\* |
| [LTX-2.5 video to video](../../assets/templates/ltx-2.5-video-to-video.graft) | 768x512, 121 frames | 30 s (20 s)\* | 19.1 GB | – |
| [LTX-2.5 audio to video](../../examples/ltx-2.5-audio-to-video.graft) | 768x512, 121 frames | 27 s (19 s)\* | 19.9 GB | – |
| [LTX-2.5 control video to video](../../examples/ltx-2.5-ic-lora-control.graft) | 768x512, 49 frames | 28 s (13 s)\* | 16.7 GB | – |
| [LTX-2.5 image to video with sound, two stages](../../examples/ltx-2.5-i2v-two-stage.graft) | 1536x1024, 49 frames | 32 s (23 s)\* | 19.4 GB | – |
| [LTX-2.5 text to video with sound, 1536x1024 at 48 fps](../../examples/ltx-2.5-dfr.graft) | 1536x1024, 97 frames | 115 s (101 s)\* | 19.2 GB | – |
| [LTX-2.5 text to video with sound, 2 seconds](../../examples/ltx-2.5-t2v-distilled.graft) | 768x512, 49 frames | 19 s (11 s)\* | 16.7 GB | – |
| [LTX-2.5 video to audio](../../examples/ltx-2.5-video-to-audio.graft) | 768x512, 121 frames | 34 s (20 s)\* | 17.7 GB | – |
