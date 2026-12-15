# Qwen-Image-Layered decode

Decode a sampled Qwen-Image-Layered latent into its RGBA layers, top layer first (the release decodes the background first; the list is reversed so it stacks like Save layers as PSD and Load PSD): a list of images and a list of their alphas (1 = opaque). The latent's first row (the recomposed picture) is not part of the output; VAE decode shows every row in RGB.

## Inputs

- **VAE** (`Vae<A>`)
- **latent** (`Latent<A>`)

## Outputs

- **layers** (`List<Image>`)
- **alphas** (`List<Mask>`)
- **count** (`Int`)

Node type `graft.core@1.0/QwenImageLayeredDecode`, category `latent/vae`.
