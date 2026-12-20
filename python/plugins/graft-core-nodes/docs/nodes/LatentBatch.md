# Batch latents

Concatenate latents into one batch; later items are resized to the first one's size (bilinear). A clip's frame rate is the first one's.

## Inputs

- **items** (`Latent<A>`): The "Add latent" row under the last one adds another (a click, a wire dropped on it, or Alt+A with the node selected); the x on a row takes it out and the ones below move up. At least two are needed. An empty one is left out.

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.core@1.0/LatentBatch`, category `latent/batch`.
