# Wan HuMo trim references

Drop the reference pictures' latent frames that Wan HuMo to video appends after the clip, so VAE decode video gives only the generated frames. Takes the positive conditioning of the same Wan HuMo node.

## Inputs

- **latent** (`Latent<A>`)
- **positive** (`Conditioning<A>`)

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.core@1.0/WanHuMoTrimLatent`, category `latent/video`.
