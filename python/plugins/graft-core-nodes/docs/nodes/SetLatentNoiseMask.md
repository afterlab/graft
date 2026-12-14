# Set latent noise mask

Attach an inpaint mask (1 = repaint, 0 = keep) to a latent; samplers keep the unmasked region on the original.

## Inputs

- **latent** (`Latent<A>`)
- **mask** (`Mask`)

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.core@1.0/SetLatentNoiseMask`, category `latent/inpaint`.
