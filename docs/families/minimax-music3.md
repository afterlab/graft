# MiniMax Music 3

Arch id `minimax_music3`: a music description (a structured caption) and lyrics with section tags to a song, up to 6
minutes of 44.1 kHz stereo. Code: `graft_music/minimax_music3` in the music pack; sources and licences in
`minimax_music3/configs/minimax_music3/SOURCE.md` (diffusers, Apache-2.0). The weights carry MiniMax's own community
licence (commercial use with attribution and revenue terms).

## Files

| Model (placeholder names) | Kind | What it is |
|---|---|---|
| `music3-text-encoder.safetensors`: full bf16, pruned bf16 or pruned int8 (ConvRot) | `text_encoder` | the global LLM (Qwen3-8B layout: 36 layers, hidden 4096, 32 heads / 8 key-value), the local LLM (4 layers, 16 heads, seven 1,024-entry codebooks) and the tokenizer (`tokenizer_json`) |
| `music3-dit.safetensors`: fp32, fp16 or int8 (ConvRot) | `diffusion_model` | the flow transformer (36 layers, hidden 2048, 32 heads of 64, partial rotary 32) and the condition encoder |
| `music3-flow-vae-decoder.safetensors` (fp32) | `vae` | the Flow-VAE decoder (DAC style, upsampling 8 8 4 2 = 512 samples per latent frame, 128 = 2 x 64 latent channels) |

The diffusers vocoder file (`vocoder/diffusion_pytorch_model.safetensors`) also loads as the VAE.

## Nodes

- `LoadMiniMaxMusic3`: the three files; outputs `Clip<minimax_music3>` (the language models), `Model<minimax_music3>` (the
  DiT) and `Vae<minimax_music3>` (the decoder; it also loads with Load VAE, and VAE decode audio serves it).
- `MiniMaxMusic3Generate`: caption (structured caption form) and lyrics (lyrics editor; tags lower-cased, each on its
  own line, text after a tag on its line dropped, as upstream) to the song's frames, 25 per second, until the model ends
  the song or `max_seconds`. Per frame the global LLM samples one of 16,384 semantic codes and the local LLM the seven
  residual codes, each with guidance 1.5 against the prompt with its words blanked and top-k 50. At most 5,000 prompt
  tokens and 9,000 frames.
- `MiniMaxMusic3Synthesize`: flow matching from the frames' hidden states to latents, in windows of 200 frames with a
  hop of 100 (each window blended into the previous one over 172 latent frames); 30 Euler steps per window and guidance
  1.7 against an empty condition by default. Seed -1 continues the generate node's random stream (one seed for the whole
  song, the same codes and latents as the diffusers pipeline with a CPU generator).
- `MiniMaxMusic3Decode`: latents to audio in exact 1024-frame tiles with a 32-frame halo.

## Limits

- Text to music only: no reference audio, no continuation or editing of a given song.
- The output rate is the decoder's 44.1 kHz (its config); the model card's 32 kHz does not match the files.
- Memory: the language models are 16.7 GB in bf16 (pruned) or 9.2 GB in int8, plus about 0.3 MB of key/value cache per
  token (5 minutes: about 4 GB); the DiT 4.9 GB in fp16. They are used one after the other.
- Watermark: none upstream, none added.

## Checked with the real files

- The rvq depth decoder file of MiniMax's release is not needed: the text encoder file carries the local decoder (4 layers, 8 codebooks) and the tokenizer.
- The output is 44,100 Hz stereo. A 30 s song takes 49 s on a 24 GB card (peak 16 GB; 750 frames, 178 prompt tokens), with the int8 (ConvRot) text encoder
  and with the pruned bf16 one (same prompt, different codes). Offline; no clipped samples with int8, 13 samples at full scale with bf16.
- The fp32 DiT was not run.

## Measured for 0.1.0

 What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB |
|---|---|---|---|---|
| [MiniMax Music 3 song](../../assets/templates/minimax-music3-song.graft) | 30.0 s of sound | 50 s (13 s) | 16.0 GB | 47 s, 9.4 GB |
| [MiniMax Music 3 song from a caption and lyrics](../../python/plugins/graft-music/examples/minimax-music3-song.graft) | 30.0 s of sound | 42 s (13 s) | 13.8 GB | 43 s, 9.5 GB |
