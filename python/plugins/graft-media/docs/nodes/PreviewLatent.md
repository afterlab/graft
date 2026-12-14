# Preview latent

A fast approximate picture of a latent, with no VAE: the architecture's latent-to-RGB map (the core pack's fitted preview maps), enlarged 8x with bilinear filtering. Colours and detail are approximate; use a VAE decode for the real image. An architecture without a map shows structure only.

## Inputs

- **latent** (`Latent<A>`)

## Outputs

- **files** (`List<File<image/png>>`)

Node type `graft.media@1.0/PreviewLatent`, category `preview`.
