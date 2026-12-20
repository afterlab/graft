# SeedVR2 upscale image

Restore and upscale images with SeedVR2 in one step: each image is resized to the target size (scale, or the short side in px), encoded, cleaned by the transformer and decoded, then its colours are fixed against the resized input. Each image of a batch is a separate one-frame clip.

## Inputs

- **model** (`Model<seedvr2>`)
- **vae** (`Model<seedvr2_vae>`)
- **image** (`Image`)
- **scale** (`Float`, default 2.0): Output size as a multiple of the input (when resolution is 0).
- **resolution** (`Int`, default 0): Short side of the output in px, aspect kept (0 = use scale).
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})
- **Color fix** (`String`, default wavelet): wavelet: keep the input's low-frequency colours under the restored detail (the release's); adain: match each channel's mean and spread; none: the model's colours.
- **tile_size** (`Int`, default 1024, advanced): VAE tile size in output px for large frames (0 = no tiling). Frames up to this size are processed whole; smaller tiles are taken when the card cannot hold this size.
- **tile_overlap** (`Int`, default 128, advanced): Overlap of VAE tiles in px.
- **input_noise** (`Float`, default 0.0, advanced): Noise mixed into the encoded input before the step (0 = the release; a little can soften heavy artefacts).
- **CFG** (`Float`, default 1.0, advanced): Classifier-free guidance against the release's negative embedding (1 = off, one transformer pass).

## Outputs

- **image** (`Image`)

Node type `graft.restore@1.1/SeedVR2Upscale`, category `restore/seedvr2`.
