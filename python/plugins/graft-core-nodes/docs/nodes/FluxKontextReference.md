# FLUX.1 Kontext reference

Attach the VAE-encoded image a FLUX.1 Kontext dev edit starts from. Its tokens join the sequence the transformer attends to; the output keeps the target's size. Use guidance 2.5. Other edit models take Reference latent.

## Inputs

- **conditioning** (`Conditioning<flux1>`)
- **latent** (`Latent<flux1>`): The encoded reference image (VAE Encode).

## Outputs

- **conditioning** (`Conditioning<flux1>`)

Node type `graft.core@1.0/FluxKontextReference`, category `conditioning/guidance`.
