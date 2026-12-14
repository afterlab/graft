# graft-ltx

LTX-2.5 pack for Graft: the VAEs, the audio path and the latent upscalers. (The DiT, text connectors and sampling are added to this
pack by the model package that follows.) Model code is a port of the Apache-2.0 reference code (`src/graft_ltx/SOURCE.md`); the weights
are under the LTX-2.x Community License and are never bundled.

## Files

| File | Where | Notes |
|---|---|---|
| Video VAE, convolutional decoder | `vae/` | 128-channel latents, 32x in space, 8x in time (`8n+1` frames, sides multiples of 32). Encoder and decoder. |
| Video VAE, diffusion decoder (DiffVAE) | `vae/` | Same encoder and latents; the decoder is a one-step neighbourhood-attention diffusion decoder. Sharper, slower, needs more VRAM; its noise uses a fixed seed. |
| Audio VAE + vocoder + bandwidth extension | `audio/` | One file. Stereo audio at any rate in, 8 x 16 latents per frame at 25 frames per second, 48 kHz stereo out. Always fp32. |
| Spatial x2 and temporal x2 latent upscalers | `upscale/` | Raw-latent networks; the node denormalises with the VAE's statistics and normalises again. |

## Nodes

- **LTX latent upscale** (`video/ltx`): latent + upscaler file + the video VAE -> latent doubled in space (spatial file) or in time
  (temporal file, `2F - 1` latent frames).
- The VAEs register in the VAE registry, so **Load VAE**, **VAE encode**, **VAE decode** and **VAE encode / decode audio** serve them. An
  image batch given to VAE encode is one clip (1 frame, or `8n+1` frames); VAE decode returns the frames as an image batch.

## Defaults and limits

- Video decode and encode tile in time by free VRAM (about a fifth per tile, 16 frames of overlap, linear blend); spatial tiles follow
  the tile size of the VAE nodes. The diffusion decoder tiles its last stage at 768 px / 80 frames with 704 px / 56 frame strides.
- The diffusion decoder's neighbourhood attention uses compiled flex attention on CUDA for large grids; on CPU it only runs small grids.
- An audio round trip returns `(4T - 3) * 480` samples for `T` latent frames (the causal decoder drops 3 mel frames).
- The bandwidth-extension and mel front end follow the file's own configuration block.
