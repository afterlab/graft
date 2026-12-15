# Batch latents

Concatenate latents into one batch; later items are resized to the first one's size (bilinear).

## Inputs

- **items** (`Latent<A>`)

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.core@1.0/LatentBatch`, category `latent/batch`.
