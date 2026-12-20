# VAE decode video

Decode a video latent into a clip at the latent's fps (or the one given), with optional audio fitted to the clip's length. Long latents run in time chunks; tiled (or short of memory) in spatial tiles.

## Inputs

- **VAE** (`Vae<A>`)
- **latent** (`Latent<A>`)
- **FPS** (`Float`, default 0.0): 0 = the latent's fps (else the model family's).
- **audio** (`Audio`, optional)
- **tiled** (`Bool`, default false)
- **tile_size** (`Int`, default 512, advanced): Tile side in pixels.
- **overlap** (`Int`, default 64, advanced): Tile overlap in pixels.
- **temporal_chunk** (`Int`, default 0, advanced): Latent frames per time chunk after the first (VAEs that chunk in time); 0 = the VAE's own choice.
- **crop_to** (`String`, default "", advanced): WxH: crop the picture (centred) to this size. Leave it empty: a size the family cannot sample directly is cropped back by itself.

## Outputs

- **video** (`Video`)

Node type `graft.core@1.1/VAEDecodeVideo`, category `latent/vae`.
