# VAE decode with alpha

Decode a latent with an RGBA VAE (Qwen-Image-Layered, Qwen-Image 2.1) into an image and its alpha (a mask with 1 = opaque).

## Inputs

- **VAE** (`Vae<A>`)
- **latent** (`Latent<A>`)
- **crop_to** (`String`, default "", advanced): WxH: crop the picture (centred) to this size. Leave it empty: a size the family cannot sample directly is cropped back by itself.

## Outputs

- **image** (`Image`)
- **alpha** (`Mask`)

Node type `graft.core@1.1/VAEDecodeAlpha`, category `latent/vae`.
