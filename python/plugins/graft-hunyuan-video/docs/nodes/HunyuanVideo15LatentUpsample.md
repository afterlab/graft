# Latent upsample (HunyuanVideo 1.5)

Bring a finished HunyuanVideo 1.5 latent (480p, or 720p for 1080p) to a larger frame size with the release's latent upsampler: each frame is resized to width x height / 16 and refined by the upsampler file (the 720p one for 1280x720, the 1080p one for 1920x1088). Feed the result to Super-resolution (HunyuanVideo 1.5); decoding it directly gives a soft preview of the upscale.

## Inputs

- **latent** (`Latent<hunyuan_video15>`)
- **upsampler** (`ModelFile<latent_upscaler>`): hunyuanvideo15_latent_upsampler_720p or _1080p.
- **width** (`Int`, default 1280)
- **height** (`Int`, default 720)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **latent** (`Latent<hunyuan_video15>`)

Node type `graft.hunyuan_video@1.0/HunyuanVideo15LatentUpsample`, category `latent/upscale`.
