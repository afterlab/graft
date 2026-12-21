# Sampler

Denoise a latent with a model and conditioning (SDXL eps / v / v-ztsnr, FLUX and other flow models; two-expert models with a second model).

## Inputs

- **model** (`Model<A>`)
- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`, optional)
- **latent** (`Latent<A>`)
- **seed** (`Seed`, default {"mode": "random", "value": 0})
- **steps** (`Int`, default 28)
- **CFG** (`Float`, default 6.0): Classifier-free guidance scale, the same for every model: 1 runs one pass and does not read the negative prompt, more follows the prompt closer (FLUX takes its guidance from the conditioning).
- **sampler** (`String`, default euler)
- **scheduler** (`String`, default normal)
- **denoise** (`Float`, default 1.0)
- **CFG rescale** (`Float`, default 0.0, advanced): CFG rescale (phi): pull the guided prediction back to the conditional one's spread.
- **region** (`Opaque<graft.core.crop>`, optional, advanced): Where this latent sits in a larger picture (a crop from Crop to mask): control maps and adapter masks given for the whole picture are cut to it.
- **sigmas** (`List<Float>`, optional, advanced): A schedule that replaces the scheduler's (steps and denoise are then ignored): descending sigmas, usually ending in 0; for flow models sigma is the time t in [0, 1].
- **Second expert** (`Model<A>`, optional, advanced): The low-noise expert of a two-expert model (Wan 2.2 A14B): it takes over from the model at the family's boundary, in the same run.
- **CFG (second expert)** (`Float`, default -1.0, advanced): CFG while the second expert runs; -1 uses CFG.

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.core@1.3/Sampler`, category `sampling`.
