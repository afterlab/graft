# Super-resolution (HunyuanVideo 1.5)

Condition a HunyuanVideo 1.5 super-resolution model (720p or 1080p sr_distilled) on an upsampled latent from Latent upsample (HunyuanVideo 1.5): noise is added to it (noise_augmentation) and the transformer reads it next to a fresh noise latent, which this node outputs empty at the same size. Sample at CFG 1, 6 steps (720p) or 8 (1080p), denoise 1. For an image-to-video clip, wire the start image and the VAE so the first frame stays the picture; the prompt conditionings may be the ones the first pass used.

## Inputs

- **positive** (`Conditioning<hunyuan_video15>`)
- **negative** (`Conditioning<hunyuan_video15>`)
- **latent** (`Latent<hunyuan_video15>`): The upsampled latent.
- **noise_augmentation** (`Float`, default 0.7): How much noise covers the upsampled latent: more lets the model redraw more detail, less keeps it closer.
- **seed** (`Seed`, default {"mode": "fixed", "value": 0}, advanced): The noise added to the low-resolution clip.
- **VAE** (`Vae<hunyuan_video15>`, optional)
- **start_image** (`Image`, optional)

## Outputs

- **positive** (`Conditioning<hunyuan_video15>`)
- **negative** (`Conditioning<hunyuan_video15>`)
- **latent** (`Latent<hunyuan_video15>`)

Node type `graft.hunyuan_video@1.1/HunyuanVideo15SuperResolution`, category `conditioning/video`.
