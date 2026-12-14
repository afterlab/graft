# VAE decode with alpha

Decode a latent with an RGBA VAE (Qwen-Image-Layered, Qwen-Image 2.1) into an image and its alpha (a mask with 1 = opaque).

## Inputs

- **VAE** (`Vae<A>`)
- **latent** (`Latent<A>`)

## Outputs

- **image** (`Image`)
- **alpha** (`Mask`)

Node type `graft.core@1.0/VAEDecodeAlpha`, category `latent/vae`.
