# VAE encode with alpha

Encode an image and its alpha with an RGBA VAE (Qwen-Image-Layered, Qwen-Image 2.1). Alpha is a mask with 1 = opaque; without one the image is opaque. Sides are cropped to the VAE's multiple.

## Inputs

- **VAE** (`Vae<A>`)
- **image** (`Image`)
- **alpha** (`Mask`, optional): 1 = opaque, 0 = transparent (resized to the image if it differs).

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.core@1.0/VAEEncodeAlpha`, category `latent/vae`.
