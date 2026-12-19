# LTX DFR temporal refine

One temporal round of DFR: the temporal latent upscaler doubles the canvas in time (and the frame rate), then the canvas is denoised in tiles cut on the keyframe seams (2, 4, ... tiles in rounds 1, 2, ...): each tile holds its seam keyframes at 0.95, generates a new keyframe in the middle of every segment and listens to its window of the stage-1 audio, which stays as it is; ancestral Euler with eta 0.5 on 0.975, 0.909375, 0.725, 0.421875. The tiles are stitched on the seams and the keyframes merged. Run it once per doubling.

## Inputs

- **model** (`Model<ltx2>`)
- **positive** (`Conditioning<ltx2>`)
- **latent** (`Latent<ltx2>`): The latent of the previous DFR node.
- **DFR keyframes** (`Opaque<graft.ltx.dfr_keyframes>`)
- **Temporal upscaler** (`ModelFile<latent_upscaler>`)
- **VAE** (`Vae<ltx2>`): The LTX-2.5 video VAE (its latent statistics).
- **seed** (`Seed`, default {"mode": "random", "value": 0})
- **sigmas** (`String`, default 0.975, 0.909375, 0.725, 0.421875, advanced)
- **eta** (`Float`, default 0.5, advanced): Ancestral noise of each step.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **latent** (`Latent<ltx2>`)
- **DFR keyframes** (`Opaque<graft.ltx.dfr_keyframes>`)

Node type `graft.ltx@1.0/LTXDFRTemporalRefine`, category `video/ltx`.
