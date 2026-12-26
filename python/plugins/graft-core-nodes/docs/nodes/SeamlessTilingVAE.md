# Seamless tiling (VAE)

Make a VAE treat pictures as tiles: at each edge it sees what lies on the other side, so a picture encoded or decoded with it joins without a seam. For the picture and video VAEs. The picture's sides should be multiples of the model's step: what is cropped off is missing at the join.

## Inputs

- **VAE** (`Vae<A>`)
- **Tile left to right** (`Bool`, default true): The left and right edges join.
- **Tile top to bottom** (`Bool`, default true): The top and bottom edges join.

## Outputs

- **VAE** (`Vae<A>`)

Node type `graft.core@1.0/SeamlessTilingVAE`, category `latent/vae`.
