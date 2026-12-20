# XY sweep: LoRA strength

One image per LoRA strength (x) and CFG scale (y) in a labelled grid. SDXL-family checkpoints. Sweep values are numbers separated by commas.

## Inputs

- **X values** (`String`, optional, default 0, 0.5, 1)
- **Y values** (`String`, optional, default 4, 6, 8)
- **Title** (`String`, optional, default XY sweep: LoRA strength)
- **Model** (`Model<A>`)
- **Text encoder** (`Clip<A>`)
- **LoRA** (`ModelFile<lora>`)
- **Prompt** (`String`, optional, default a lighthouse on a cliff at dusk, waves breaking, warm lamp light)
- **Negative prompt** (`String`, optional, default lowres, bad anatomy, watermark)
- **Latent** (`Latent<A>`)
- **VAE** (`Vae<A>`)
- **Seed** (`Seed`, optional, default {"mode": "fixed", "value": 42})
- **Steps** (`Int`, optional, default 20)

## Outputs

- **Grid** (`Image`)

Node type `graft.utils@1.0/XYLora`, category `sweep`.
