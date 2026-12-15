# XY sweep: seed

One image per seed (x) and CFG scale (y) in a labelled grid. Sweep values are numbers separated by commas.

## Inputs

- **X values** (`String`, optional, default 1, 2, 3)
- **Y values** (`String`, optional, default 4, 6, 8)
- **Title** (`String`, optional, default XY sweep: seed)
- **Model** (`Model<A>`)
- **Positive** (`Conditioning<A>`)
- **Negative** (`Conditioning<A>`)
- **Latent** (`Latent<A>`)
- **VAE** (`Vae<A>`)
- **Steps** (`Int`, optional, default 20)

## Outputs

- **Grid** (`Image`)

Node type `graft.utils@1.0/XYSeed`, category `sweep`.
