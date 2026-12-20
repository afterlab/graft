# Stable Audio 3

Arch id `stable_audio` (256-channel audio latents, 4096x, 44.1 kHz stereo; the audio latent table's id for this autoencoder).
Code: `python/plugins/graft-music/src/graft_music/stable_audio3`; sources in `stable_audio3/SOURCE.md` (MIT, Apache-2.0).
Example: `python/plugins/graft-music/examples/stable-audio-3-proof.graft`; template: `assets/templates/stable-audio-3-music.graft`.

## Files

| File | Kind / arch | Loader node |
|---|---|---|
| `stable-audio-3-small-music`, `-small-sfx`, `-medium` checkpoints (distilled; each holds the network, the duration embedder, the text padding embedding and the SAME autoencoder) | `diffusion_model` / `stable_audio` | Load Stable Audio 3 model |
| the same checkpoint (`pretransform.model.*`), or a standalone SAME file | `vae` / `stable_audio` | Load Stable Audio 3 VAE or Load VAE |
| `t5gemma_b_b_ul2.safetensors` (one file, tokenizer inside) | `text_encoder` / `t5gemma_b` | Load Stable Audio 3 text encoder |
| `*_base` checkpoints (small music, small sfx, medium) | `diffusion_model` / `stable_audio` | Load Stable Audio 3 model (variant base) |

- The variant is read from the file name (`base` -> base), or set on the loader. The network's size and options (width,
  depth, differential attention, memory tokens, local-condition width, time features) come from the tensor shapes.
- SAME comes in two sizes (small: chunked attention; large: sliding-window attention with sine-gated blocks); the shapes pick one.

## Nodes

- **Stable Audio 3 generate**: `text2audio` (noise to audio), `audio2audio` (the source noised to `init_noise_level`, then denoised
  from there), `inpaint` (`region_start` to `region_end` of the source is regenerated and the rest kept, one region) and
  `continue` (the source kept, written on to `duration`). Inpaint and continue use the model's local condition (mask and
  masked source latent), started from pure noise. Duration is up to 380 s (the duration embedder clamps at 384; small models are
  trained to 120 s, medium to 380 s). Seed and the CPU noise are the same on any GPU; the ping-pong re-noise is seeded from it.
  - Distilled: 8 ping-pong steps, no guidance (cfg 1). Base: 50 Euler steps with guidance 5 and an optional negative prompt.
    `steps` and `cfg` override (0 = the variant's default); `logsnr_min` / `logsnr_max` are the release's schedule ends.
  - The prompt is encoded with T5Gemma (256 tokens, no special tokens); unused text positions carry the checkpoint's learned
    padding embedding. An empty negative prompt is the unconditional pass.
- **Load Stable Audio 3 model**, **Load Stable Audio 3 VAE**, **Load Stable Audio 3 text encoder**.
- LoRA: Load LoRA applies a LoRA (PEFT or kohya names of the network, with or without a `transformer.` / `diffusion_model.` prefix) to
  the model; the shared nodes Empty audio latent (`stable_audio`), VAE encode / decode audio and Audio latent mask work with it.

## Limits

- Attention is plain SDPA. The release says medium needs Flash Attention 2; on a real run the medium model shows no artefacts in the spectrogram with
  SDPA, but its output was not compared with Flash Attention 2.
- No multi-region inpaint, no streaming; a text-to-audio run passes an all-zero local condition (what ComfyUI does; diffusers omits
  it, which differs only by the local embedder's biases).
- The decoded audio is not spliced with the source after inpaint or continue (the model reproduces the kept part from the latent).

## Checked with the real files

Distilled small music, small sfx and medium (8 steps, no guidance), offline: the six records of the example (music, inpaint, variation, continuation,
sound effect and a 30 s medium pad) run in 5.4 s on a second run (peak 7.2 GB on the card). Dry loads of the real checkpoints find every tensor (small music
and small sfx 685, medium and medium base 997, none missing or unexpected); the base variants were only loaded dry. The same seed twice gives identical
audio, a decode of 323 frames shows no seam at 11.85 s and 23.70 s, and the all-zero local condition gives music, not noise or silence. Inpaint keeps the
unmasked part (about 19.5 dB against the source through the autoencoder).

## Measured for 0.1.0

 What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 8 GB |
|---|---|---|---|---|
| [Stable Audio 3 music](../../assets/templates/stable-audio-3-music.graft) | 10.0 s of sound | 4.2 s\* | – | 4.2 s\* |
| [Stable Audio 3 music, inpaint, variation, continuation, sound effect and medium](../../python/plugins/graft-music/examples/stable-audio-3-proof.graft) | 30.0 s of sound | 5.4 s (0.7 s)\* | – | – |
