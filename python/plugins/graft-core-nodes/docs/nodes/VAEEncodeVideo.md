# VAE encode video

Encode a clip with a video VAE into one video latent [1, C, T, h, w] that keeps the clip's fps. Frames are cut to the VAE's frame rule (e.g. 4n+1) and sides to its multiple. Long clips run in time chunks and, when tiled or short of memory, in spatial tiles.

## Inputs

- **VAE** (`Vae<A>`)
- **video** (`Video`)
- **tiled** (`Bool`, default false): Encode in overlapping spatial tiles.
- **tile_size** (`Int`, default 512, advanced): Tile side in pixels.
- **temporal_chunk** (`Int`, default 0, advanced): Latent frames per time chunk after the first (VAEs that chunk in time); 0 = the VAE's own choice.

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.core@1.0/VAEEncodeVideo`, category `latent/vae`.
