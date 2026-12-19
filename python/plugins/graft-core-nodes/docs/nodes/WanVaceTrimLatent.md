# Wan VACE trim references

Drop the reference pictures' latent frames that Wan VACE puts before the clip, so VAE decode video gives only the generated frames. Takes the positive conditioning of the same Wan VACE node (no references: unchanged).

## Inputs

- **latent** (`Latent<A>`)
- **positive** (`Conditioning<A>`)

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.core@1.0/WanVaceTrimLatent`, category `latent/video`.
