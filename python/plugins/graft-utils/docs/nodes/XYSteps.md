# XY sweep: steps

One image per step count (x) and CFG scale (y) in a labelled grid. Sweep values are numbers separated by commas.

## Inputs

- **X values** (`String`, optional, default 10, 20, 30)
- **Y values** (`String`, optional, default 4, 6, 8)
- **Title** (`String`, optional, default XY sweep: steps)
- **Model** (`Model<A>`)
- **Positive** (`Conditioning<A>`)
- **Negative** (`Conditioning<A>`)
- **Latent** (`Latent<A>`)
- **VAE** (`Vae<A>`)
- **Seed** (`Seed`, optional, default {"mode": "fixed", "value": 42})

## Outputs

- **Grid** (`Image`)

Node type `graft.utils@1.0/XYSteps`, category `sweep`.
