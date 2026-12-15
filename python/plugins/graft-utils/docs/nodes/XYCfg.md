# XY sweep: CFG and steps

One image per CFG scale (x) and step count (y) in a labelled grid. Sweep values are numbers separated by commas.

## Inputs

- **X values** (`String`, optional, default 3, 5, 7)
- **Y values** (`String`, optional, default 12, 20, 28)
- **Title** (`String`, optional, default XY sweep: CFG and steps)
- **Model** (`Model<A>`)
- **Positive** (`Conditioning<A>`)
- **Negative** (`Conditioning<A>`)
- **Latent** (`Latent<A>`)
- **VAE** (`Vae<A>`)
- **Seed** (`Seed`, optional, default {"mode": "fixed", "value": 42})

## Outputs

- **Grid** (`Image`)

Node type `graft.utils@1.0/XYCfg`, category `sweep`.
