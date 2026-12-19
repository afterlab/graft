# LTX DFR upscale

Double a DFR canvas in space with the spatial latent upscaler, keyframes included: upscale passes every keyframe through the upscaler on its own (before stage 2); rebuild decodes each keyframe to a picture, enlarges it 2x (Lanczos) and encodes it again (before the spatial epilogue, whose keyframes are finished frames pinned clean). The audio is kept.

## Inputs

- **latent** (`Latent<ltx2>`)
- **DFR keyframes** (`Opaque<graft.ltx.dfr_keyframes>`)
- **Spatial upscaler** (`ModelFile<latent_upscaler>`)
- **VAE** (`Vae<ltx2>`)
- **keyframes_method** (`String`, default upscale)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **latent** (`Latent<ltx2>`)
- **DFR keyframes** (`Opaque<graft.ltx.dfr_keyframes>`)

Node type `graft.ltx@1.0/LTXDFRUpscale`, category `video/ltx`.
