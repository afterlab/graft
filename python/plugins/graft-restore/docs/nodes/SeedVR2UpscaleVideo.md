# SeedVR2 upscale video

Restore and upscale a video clip with SeedVR2 in one step per batch of frames: frames are processed in batches of batch_frames (the transformer's temporal windows span 4 latent frames, about 16 frames), consecutive batches overlap by overlap frames and are cross-faded there. Frame rate and audio are kept.

## Inputs

- **model** (`Model<seedvr2>`)
- **vae** (`Model<seedvr2_vae>`)
- **video** (`Video`)
- **scale** (`Float`, default 2.0): Output size as a multiple of the input (when resolution is 0).
- **resolution** (`Int`, default 0): Short side of the output in px, aspect kept (0 = use scale).
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})
- **Color fix** (`String`, default wavelet): wavelet: keep the input's low-frequency colours under the restored detail (the release's); adain: match each channel's mean and spread; none: the model's colours.
- **tile_size** (`Int`, default 1024, advanced): VAE tile size in output px for large frames (0 = no tiling). Frames up to this size are processed whole; smaller tiles are taken when the card cannot hold this size.
- **tile_overlap** (`Int`, default 128, advanced): Overlap of VAE tiles in px.
- **input_noise** (`Float`, default 0.0, advanced): Noise mixed into the encoded input before the step (0 = the release; a little can soften heavy artefacts).
- **CFG** (`Float`, default 1.0, advanced): Classifier-free guidance against the release's negative embedding (1 = off, one transformer pass).
- **batch_frames** (`Int`, default 33): Frames per batch, best 1 + a multiple of 4 (others are padded); more frames = more temporal consistency and more memory.
- **overlap** (`Int`, default 4): Frames shared by consecutive batches, cross-faded.

## Outputs

- **video** (`Video`)

Node type `graft.restore@1.0/SeedVR2UpscaleVideo`, category `restore/seedvr2`.
