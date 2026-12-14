# Krea 2 edit reference

Fit a picture to the output size (the edit LoRAs' trained protocol), encode it with the VAE and attach it as a reference to the positive prompt of a Krea 2 edit. Chain two for two-picture edits (scene first, then subject). The negative needs none: it shares the positive's references.

## Inputs

- **conditioning** (`Conditioning<A>`)
- **VAE** (`Vae<A>`)
- **image** (`Image`)
- **target** (`Latent<A>`): The latent the sampler starts from (Empty latent): the output size.
- **fit** (`String`, default fit): fit: keep the picture's aspect inside the output (trained); crop: centre-crop to the output's aspect.
- **position** (`String`, default aligned): aligned: on the output's layout (trained); beside: next to the canvas, so the layout is free (a person into a scene: scene aligned, person beside); bag of features: experimental.
- **boost** (`Float`, default 1.0): Pull toward the reference's look (above 1) or loosen it (below 1); 1 is off.

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/Krea2EditReference`, category `conditioning/guidance`.
