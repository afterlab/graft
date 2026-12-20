# LTX latent upscale

Double an LTX-2.5 video latent with a latent upscaler: the spatial upscaler doubles height and width (run the second sampling stage at 2x), the temporal one doubles the frames. The latent is denormalised with the VAE's statistics, upscaled and normalised again, so give the VAE the latent came from. A joint audio-video latent keeps its audio part.

## Inputs

- **latent** (`Latent<A>`)
- **upscaler** (`ModelFile<latent_upscaler>`)
- **VAE** (`Vae<A>`): The LTX-2.5 video VAE (only its latent statistics are used).
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.ltx@1.1/LTXLatentUpscale`, category `video/ltx`.
